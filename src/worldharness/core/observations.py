"""Separate internal robot/evaluator state from the allowlisted Agent input.

RGB is native uint8 HWC. No deployment transforms, simulator imports or model
clients belong here. Serialization is built from named fields, never debug dicts.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from numbers import Real
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from PIL import Image

from worldharness.core.action_units import ROBOT_ACTIONS, TERMINAL_ATOMS, RIGHT_ARM_ATOMS, arm_primitive
from worldharness.core.observation_config import ObservationConfig
from worldharness.core.robot_cameras import ADDITIONAL_RGB_NAMES, RGB_TO_VIEW
from worldharness.core.sensor_observations import PerceptionEstimate, SensorReadings
from worldharness.core.camera_geometry import CameraGeometry


@dataclass(frozen=True)
class ControllerState:
    """Internal control/readback; only a named robot projection reaches Agent input."""
    base_pose: dict[str, Any]
    base_velocity: dict[str, Any] | None
    ee_pose: dict[str, Any] | None
    joint_state: dict[str, Any]
    gripper_state: dict[str, Any] | None
    controller_status: dict[str, Any]
    # Compatibility readback for the human GUMI/MCP diagnostics.
    proprioception: dict[str, Any] | None = None
    base_control: dict[str, Any] = field(default_factory=dict)
    arm_control: dict[str, Any] = field(default_factory=dict)
    gripper_control: dict[str, Any] = field(default_factory=dict)
    sensor_feedback: RobotSensorFeedback | None = None
    trunk_control: dict[str, Any] = field(default_factory=dict)
    right_arm: ControllerState | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class EvaluatorState:
    """Privileged task/object data, separate even from ControllerState."""
    task_metadata: dict[str, Any]
    task_state: dict[str, Any]
    object_poses: dict[str, Any]
    grasp_attachment: dict[str, Any] = field(default_factory=dict)
    scene_state: dict[str, Any] | None = None
    hidden_relationships: dict[str, Any] | None = None
    task_success: bool | None = None
    answer_labels: dict[str, Any] | None = None
    oracle_visibility: dict[str, Any] | None = None
    scoring: dict[str, Any] | None = None


def _vector(value, length):
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError("Robot feedback vectors must have the expected finite dimensions.")
    return tuple(float(x) for x in array)


def _quaternion_rotation(quaternion):
    x, y, z, w = np.array(quaternion) / np.linalg.norm(quaternion)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@dataclass(frozen=True, slots=True)
class RobotPose:
    position_m: tuple[float, ...]
    quaternion_xyzw: tuple[float, ...]
    frame: str
    source: str = "robot_readback"

    def __post_init__(self):
        if (self.frame not in ("world", "robot_base", "episode_start_base", "odometry_local")
                or self.source not in ("robot_readback", "odometry", "forward_kinematics", "sensor_estimate")):
            raise ValueError("Robot pose needs an explicit allowed frame and readback source.")
        object.__setattr__(self, "position_m", _vector(self.position_m, 3))
        object.__setattr__(self, "quaternion_xyzw", _vector(self.quaternion_xyzw, 4))
        if self.position_m is None or self.quaternion_xyzw is None or np.linalg.norm(self.quaternion_xyzw) == 0:
            raise ValueError("Robot pose requires finite position and a valid quaternion.")

    def relative_to(self, origin: RobotPose) -> RobotPose:
        if self.frame != "world" or origin.frame != "world":
            raise ValueError("Local base readback requires world-frame robot poses.")
        q = np.array(self.quaternion_xyzw) / np.linalg.norm(self.quaternion_xyzw)
        p = np.array(origin.quaternion_xyzw) / np.linalg.norm(origin.quaternion_xyzw)
        # inverse(origin orientation) * current orientation, xyzw convention.
        v, w = -p[:3], p[3]
        relative_q = np.r_[w*q[:3] + q[3]*v + np.cross(v, q[:3]), w*q[3] - np.dot(v, q[:3])]
        position = _quaternion_rotation(p).T @ (np.array(self.position_m) - origin.position_m)
        return RobotPose(tuple(position), tuple(relative_q), "episode_start_base", self.source)


@dataclass(frozen=True, slots=True)
class RobotSensorFeedback:
    """Adapter output from real sensors/estimators; no simulator fallback.

    Current R1 simulation has no such adapter. Hardware drivers can register a
    provider on the session; enabling a config switch does not invent a reading.
    """
    base_odometry: RobotPose | None = None
    base_linear_velocity_m_s: tuple[float, ...] | None = None
    base_angular_velocity_rad_s: tuple[float, ...] | None = None
    holding_estimate: bool | None = None
    holding_source: str | None = None
    gripper_contact: tuple[bool, ...] | None = None
    contact_source: str | None = None
    sensors: SensorReadings = field(default_factory=SensorReadings)

    def __post_init__(self):
        if self.base_odometry is not None and (
                type(self.base_odometry) is not RobotPose or self.base_odometry.source != "odometry"
                or self.base_odometry.frame != "odometry_local"):
            raise ValueError("Base feedback requires declared local odometry, never world readback.")
        for name in ("base_linear_velocity_m_s", "base_angular_velocity_rad_s"):
            object.__setattr__(self, name, _vector(getattr(self, name), 3))
            if getattr(self, name) is not None and self.base_odometry is None:
                raise ValueError("Base velocity needs the odometry adapter's pose/source.")
        if self.holding_estimate is not None and (
                type(self.holding_estimate) is not bool or self.holding_source not in (
                    "gripper_force_estimator", "gripper_tactile_estimator",
                    "gripper_contact_estimator", "vision_grasp_estimator")):
            raise ValueError("Holding estimates require a named sensor-based estimator.")
        if self.gripper_contact is not None:
            contacts = tuple(self.gripper_contact)
            if not contacts or any(type(value) is not bool for value in contacts) or self.contact_source not in (
                    "gripper_contact_sensor", "gripper_tactile_sensor"):
                raise ValueError("Contact needs a declared physical sensor; scene contacts are privileged.")
            object.__setattr__(self, "gripper_contact", contacts)
        if type(self.sensors) is not SensorReadings:
            raise ValueError("Sensor adapters return typed, allowlisted readings.")


@dataclass(frozen=True, slots=True)
class AgentRobotState:
    """Explicitly permitted, compact measured proprioception in the robot frame."""
    ee_pose: RobotPose | None = None
    base_pose: RobotPose | None = None
    base_linear_velocity_m_s: tuple[float, ...] | None = None
    base_angular_velocity_rad_s: tuple[float, ...] | None = None
    gripper_width_m: float | None = None
    gripper_command_name: str | None = None
    gripper_closed: bool | None = None
    gripper_open: bool | None = None
    holding_estimate: bool | None = None
    gripper_contact: tuple[bool, ...] | None = None
    sources: Mapping = field(default_factory=dict)
    frame: str = "robot_base"
    trunk_height_m: float | None = None
    trunk_control_height_m: float | None = None
    trunk_joint_positions_rad: tuple[float, ...] | None = None
    gripper_joint_positions_m: tuple[float, ...] | None = None
    gripper_closed_width_m: float | None = None
    gripper_open_width_m: float | None = None
    gripper_closure_fraction: float | None = None
    right_arm: AgentRobotState | None = None

    def __post_init__(self):
        if self.frame != "robot_base":
            raise ValueError("Agent robot state must use the robot base frame.")
        if ((self.ee_pose is not None and (type(self.ee_pose) is not RobotPose or self.ee_pose.frame != "robot_base"))
                or (self.base_pose is not None and (
                    type(self.base_pose) is not RobotPose or self.base_pose.source != "odometry"
                    or self.base_pose.frame != "odometry_local"))):
            raise ValueError("Compact robot poses must use the typed robot readback API.")
        for name, length in (("base_linear_velocity_m_s", 3), ("base_angular_velocity_rad_s", 3)):
            object.__setattr__(self, name, _vector(getattr(self, name), length))
        if self.gripper_command_name not in (None, "HOLD", "GRASP", "RELEASE"):
            raise ValueError("Gripper command must be an existing fixed command or HOLD.")
        if self.gripper_width_m is not None and (isinstance(self.gripper_width_m, bool)
                or not np.isfinite(self.gripper_width_m) or self.gripper_width_m < 0):
            raise ValueError("Gripper width must be finite and nonnegative.")
        for name in ("gripper_closed", "gripper_open", "holding_estimate"):
            if getattr(self, name) is not None and type(getattr(self, name)) is not bool:
                raise ValueError("Gripper feedback must be a boolean or None.")
        if self.gripper_contact is not None:
            contacts = tuple(self.gripper_contact)
            if not contacts or any(type(value) is not bool for value in contacts):
                raise ValueError("Gripper contacts must be sensor booleans or unavailable.")
            object.__setattr__(self, "gripper_contact", contacts)
        object.__setattr__(self, "trunk_joint_positions_rad", _vector(self.trunk_joint_positions_rad, 4))
        object.__setattr__(self, "gripper_joint_positions_m", _vector(self.gripper_joint_positions_m, 2))
        for name in ("gripper_closed_width_m", "gripper_open_width_m", "gripper_closure_fraction"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value)):
                raise ValueError("Gripper closure measurements must be finite numbers.")
        if self.gripper_closure_fraction is not None and not 0 <= self.gripper_closure_fraction <= 1:
            raise ValueError("Gripper closure fraction must be between zero and one.")
        for name in ("trunk_height_m", "trunk_control_height_m"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not np.isfinite(value)):
                raise ValueError("Trunk height measurements must be finite numbers in metres.")
        allowed_sources = {"forward_kinematics", "joint_encoders", "finger_joint_encoders", "controller_command", "odometry",
                           "gripper_force_estimator", "gripper_tactile_estimator", "gripper_contact_estimator",
                           "vision_grasp_estimator", "gripper_contact_sensor", "gripper_tactile_sensor", "robot_joint_limits"}
        if self.right_arm is not None and (type(self.right_arm) is not AgentRobotState
                or self.right_arm.right_arm is not None):
            raise ValueError("Right-arm readback must be one typed robot state without nesting.")
        fields = set(self.__dataclass_fields__) - {"sources", "frame", "right_arm"}
        if any(key not in fields or value not in allowed_sources for key, value in self.sources.items()):
            raise ValueError("Unreviewed proprioception source.")
        for name in fields:
            if getattr(self, name) is not None and name not in self.sources:
                raise ValueError("Every visible proprioception reading needs its source.")
        object.__setattr__(self, "sources", MappingProxyType(dict(self.sources)))

    @classmethod
    def from_controller_state(cls, state: ControllerState, *, config: ObservationConfig | None = None) -> AgentRobotState:
        config = config or ObservationConfig()
        pose, grip = state.ee_pose or {}, state.gripper_state or {}
        ee_pose = (RobotPose(pose["base_position"], pose["base_quaternion_xyzw"], "robot_base", "forward_kinematics")
                   if config.ee_pose_in_base and pose.get("base_position") is not None
                   and pose.get("base_quaternion_xyzw") is not None else None)
        readings = state.sensor_feedback or RobotSensorFeedback()
        trunk_joints = (state.proprioception or {}).get("trunk_joint_positions_rad")
        if not config.trunk_state or trunk_joints is None or np.shape(trunk_joints) != (4,):
            trunk_joints = None
        values = dict(ee_pose=ee_pose, base_pose=readings.base_odometry if config.base_odometry else None,
                      base_linear_velocity_m_s=readings.base_linear_velocity_m_s if config.base_odometry else None,
                      base_angular_velocity_rad_s=readings.base_angular_velocity_rad_s if config.base_odometry else None,
                      gripper_width_m=grip.get("gripper_width_m") if config.gripper_width else None,
                      gripper_command_name=grip.get("gripper_command_name") if config.gripper_command else None,
                      gripper_closed=grip.get("gripper_closed") if config.gripper_joint_state else None,
                      gripper_open=grip.get("gripper_open") if config.gripper_joint_state else None,
                      holding_estimate=readings.holding_estimate if config.holding_estimate else None,
                      gripper_contact=readings.gripper_contact if config.gripper_contact else None,
                      trunk_height_m=(state.proprioception or {}).get("trunk_height_m") if config.trunk_state else None,
                      trunk_control_height_m=(state.proprioception or {}).get("trunk_control_height_m") if config.trunk_state else None,
                      trunk_joint_positions_rad=trunk_joints)
        if config.gripper_width:
            close = state.gripper_control.get("close_joint_positions_m")
            opened = state.gripper_control.get("open_joint_positions_m")
            values["gripper_joint_positions_m"] = grip.get("gripper_joint_positions_m")
            if close is not None and opened is not None:
                closed_width, open_width = float(np.sum(close)), float(np.sum(opened))
                if np.isfinite(closed_width) and np.isfinite(open_width) and open_width > closed_width:
                    values.update(gripper_closed_width_m=closed_width, gripper_open_width_m=open_width)
                    width = values["gripper_width_m"]
                    if width is not None:
                        values["gripper_closure_fraction"] = float(np.clip((open_width-width)/(open_width-closed_width), 0, 1))
        sources = {"ee_pose": "forward_kinematics", "base_pose": "odometry",
                   "base_linear_velocity_m_s": "odometry", "base_angular_velocity_rad_s": "odometry",
                   "gripper_width_m": "finger_joint_encoders", "gripper_command_name": "controller_command",
                   "gripper_closed": "finger_joint_encoders", "gripper_open": "finger_joint_encoders",
                   "holding_estimate": readings.holding_source, "gripper_contact": readings.contact_source,
                   "trunk_height_m": "forward_kinematics", "trunk_joint_positions_rad": "joint_encoders",
                   "trunk_control_height_m": "forward_kinematics",
                   "gripper_joint_positions_m": "finger_joint_encoders",
                   "gripper_closed_width_m": "robot_joint_limits", "gripper_open_width_m": "robot_joint_limits",
                   "gripper_closure_fraction": "finger_joint_encoders"}
        right_arm = (cls.from_controller_state(state.right_arm, config=config)
                     if state.right_arm is not None else None)
        return cls(**values, right_arm=right_arm,
                   sources={key: sources[key] for key, value in values.items() if value is not None})

    def to_dict(self):
        return {name: asdict(getattr(self, name))
                if name in ("ee_pose", "base_pose") and getattr(self, name) is not None
                else self.right_arm.to_dict() if name == "right_arm" and self.right_arm is not None
                else dict(self.sources) if name == "sources" else getattr(self, name)
                for name in self.__dataclass_fields__}

    @property
    def ee_position_m(self):
        return self.ee_pose.position_m if self.ee_pose is not None else None

    @classmethod
    def from_payload(cls, payload):
        optional = {"gripper_joint_positions_m", "gripper_closed_width_m", "gripper_open_width_m", "gripper_closure_fraction",
                    "trunk_control_height_m", "right_arm"}
        if not set(payload).issubset(cls.__dataclass_fields__) or not (set(cls.__dataclass_fields__) - optional).issubset(payload):
            raise ValueError("Unreviewed compact robot state fields.")
        poses = {name: RobotPose(**payload[name]) if payload[name] is not None else None
                 for name in ("ee_pose", "base_pose")}
        right = payload.get("right_arm")
        return cls(**dict(payload, **poses, right_arm=cls.from_payload(right) if right is not None else None))


FEEDBACK_ERRORS = frozenset((
    "arm_joint_limit",
    "ik_joint_jump", "ik_nonfinite", "ik_solver_failure", "arm_step_limit", "arm_motion_blocked",
    "target_not_reached", "motion_stalled", "controller_error", "base_motion_blocked",
    "trunk_height_limit", "trunk_joint_limit",
))
EXECUTION_STATUSES = frozenset(("completed", "target_not_reached", "timeout", "cancelled", "interrupted", "failed", "unavailable"))
FEEDBACK_METRICS = {"distance_m": "number", "delta_m": "number", "delta_base_m": "vector",
                    "angle_deg": "number", "signed_angle_deg": "number", "state": "state",
                    "signed_height_error_m": "number", "absolute_height_error_m": "number",
                    "requested_height_m": "number", "target_height_m": "number", "target_clamped": "bool",
                    "gripper_width_m": "number", "gripper_closed": "bool", "gripper_open": "bool",
                    "gripper_joint_positions_m": "vector2", "gripper_closed_width_m": "number",
                    "gripper_open_width_m": "number", "gripper_closure_fraction": "number"}


def _feedback_metrics(values: Mapping, *, strict=False) -> Mapping:
    metrics = {}
    for key, value in values.items():
        kind = FEEDBACK_METRICS.get(key)
        if kind is None:
            if strict:
                raise ValueError("Unreviewed action feedback field.")
            continue
        if value is None:
            metrics[key] = None
        elif kind == "vector":
            metrics[key] = _vector(value, 3)
        elif kind == "vector2":
            metrics[key] = _vector(value, 2)
        elif kind == "number" and isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value):
            metrics[key] = float(value)
        elif kind == "bool" and type(value) is bool:
            metrics[key] = value
        elif kind == "state" and value in ("open", "closed"):
            metrics[key] = value
        else:
            raise ValueError("Invalid action feedback metric.")
    return MappingProxyType(metrics)


@dataclass(frozen=True, slots=True)
class AgentActionFeedback:
    action: str
    execution_status: str
    target_reached: bool | None
    requested: Mapping
    estimated_motion: Mapping
    observable_error: str | None = None
    sources: Mapping = field(default_factory=dict)
    motion_stopped: bool | None = None
    command_stopped: bool | None = None

    def __post_init__(self):
        if self.action not in ROBOT_ACTIONS + TERMINAL_ATOMS or self.execution_status not in EXECUTION_STATUSES:
            raise ValueError("Invalid Agent execution status.")
        if any(value is not None and type(value) is not bool for value in (self.target_reached, self.motion_stopped, self.command_stopped)):
            raise ValueError("Execution measurements are booleans or unavailable.")
        if self.observable_error is not None and self.observable_error not in FEEDBACK_ERRORS:
            raise ValueError("Unreviewed observable controller error.")
        object.__setattr__(self, "requested", _feedback_metrics(self.requested, strict=True))
        object.__setattr__(self, "estimated_motion", _feedback_metrics(self.estimated_motion, strict=True))
        if any(key not in ("execution_status", "target_reached", "estimated_motion", "motion_stopped", "command_stopped")
               or value not in ("controller_execution", "joint_encoders_forward_kinematics", "finger_joint_encoders", "odometry")
               for key, value in self.sources.items()):
            raise ValueError("Unreviewed execution feedback source.")
        if self.estimated_motion and "estimated_motion" not in self.sources:
            raise ValueError("Actual motion requires an explicit measurement source.")
        object.__setattr__(self, "sources", MappingProxyType(dict(self.sources)))

    @classmethod
    def from_result(cls, result: dict, *, state: ControllerState | None = None,
                    config: ObservationConfig | None = None) -> AgentActionFeedback:
        config = config or ObservationConfig()
        action, reason = result["action"], result.get("reason")
        primitive = arm_primitive(action)
        if action in RIGHT_ARM_ATOMS and state is not None:
            state = state.right_arm
        requested = _feedback_metrics(result.get("requested", {}))
        if not config.action_feedback:
            return cls(action, "unavailable", None, {}, {})
        error = reason if reason in FEEDBACK_ERRORS else None
        status = ("cancelled" if result.get("cancelled") else "timeout" if result.get("timeout")
                  else "interrupted" if reason == "grasp_lost" else "failed" if error else "completed")
        actual, target, source = {}, None, None
        if primitive in ("GRASP", "RELEASE"):
            grip = state.gripper_state if state is not None else None
            if grip is not None:
                # Do not copy backend gripper_closed: assisted attachment affects it.
                if config.gripper_width:
                    actual["gripper_width_m"] = grip.get("gripper_width_m")
                    measured = AgentRobotState.from_controller_state(state, config=config)
                    for key in ("gripper_joint_positions_m", "gripper_closed_width_m", "gripper_open_width_m", "gripper_closure_fraction"):
                        value = getattr(measured, key)
                        if value is not None:
                            actual[key] = value
                if config.gripper_joint_state:
                    actual.update({key: grip.get(key) for key in ("gripper_closed", "gripper_open")})
                    target = grip.get("gripper_closed" if primitive == "GRASP" else "gripper_open")
                source = "finger_joint_encoders"
            # empty_grasp/already_holding are evaluator outcomes. A finished close
            # request is an execution receipt even when no object was attached.
        elif primitive.startswith(("MV_", "ROTATE_", "TRUNK_")):
            if config.ee_pose_in_base or primitive.startswith("TRUNK_") and config.trunk_state:
                keys = ("angle_deg", "signed_angle_deg") if primitive.startswith("ROTATE_") else ("delta_m", "delta_base_m")
                actual = _feedback_metrics({key: value for key, value in result.get("actual", {}).items() if key in keys})
                source = "joint_encoders_forward_kinematics"
                limits = (state.trunk_control if primitive.startswith("TRUNK_") else state.arm_control) if state is not None else {}
                position_limit = limits.get("translation_tolerance_m")
                if primitive.startswith("TRUNK_"):
                    single_height_target = (not result.get("parameterized")
                                            or result.get("execution", {}).get("strategy") == "metric_target")
                    residuals = {key: result[key] for key in ("signed_height_error_m", "absolute_height_error_m",
                        "requested_height_m", "target_height_m", "target_clamped")
                                 if single_height_target and key in result}
                    actual = _feedback_metrics(dict(actual, **residuals))
                    height_error = result.get("absolute_height_error_m") if single_height_target else None
                    if all(isinstance(value, Real) and np.isfinite(value)
                           for value in (height_error, position_limit)):
                        target = bool(height_error <= position_limit)
                else:
                    position_error = result.get("position_error_m")
                    orientation_error = result.get("orientation_error_deg")
                    angle_limit = limits.get("rotation_tolerance_deg") if primitive.startswith("ROTATE_") else limits.get("orientation_tolerance_deg")
                    if all(isinstance(value, Real) and np.isfinite(value) for value in (
                            position_error, orientation_error, position_limit, angle_limit)):
                        target = bool(position_error <= position_limit and orientation_error <= angle_limit)
                    if result.get("parameterized"):
                        # Aggregate arm macros retain their established feedback
                        # contract; trunk commands report their measured height.
                        target = None
        elif action.startswith("BASE_"):
            # Controller uses ideal pose internally. Never project its achieved
            # displacement/target test without a real odometry adapter.
            if state is not None and config.base_odometry and state.sensor_feedback is not None:
                reading = state.sensor_feedback.base_odometry
                if reading is not None:
                    # End pose alone does not measure this action's displacement.
                    # The source fills an odometry delta from its before/after readings.
                    source = "odometry"
        semantic_grasp_results = {"empty_grasp", "already_holding", "grasp_feedback_unavailable",
                                  "release_incomplete", "already_closed_empty"}
        if status == "completed" and result.get("completed") is False and reason not in semantic_grasp_results:
            status, error = "failed", "controller_error"
        stopped = None
        diagnostics = result.get("ik_diagnostics") or {}
        if result.get("stop_steps", 0) > 0 and result.get("recovery_completed") is not False and not (
                diagnostics.get("joint_hold") and result.get("recovery_completed") is None):
            stopped = True
        if result.get("parameterized") and result.get("macro_motion_stopped") is True:
            stopped = True
        from worldharness.core.feedback_semantics import SETTLED_MOTION_ERRORS
        if reason in SETTLED_MOTION_ERRORS or status == "timeout":
            stopped = True if result.get("stop_stability_verified") is True else None
        sources = {"execution_status": "controller_execution"}
        if actual:
            sources["estimated_motion"] = source
        if target is not None:
            sources["target_reached"] = source
        if stopped is not None:
            sources["motion_stopped"] = "controller_execution"
        command_stopped = result.get("command_stopped")
        if command_stopped is not None:
            # New receipts separate command termination from measured stillness.
            stopped = True if result.get("stop_stability_verified") is True else None
            sources.pop("motion_stopped", None)
            if stopped is not None:
                sources["motion_stopped"] = "controller_execution"
            sources["command_stopped"] = "controller_execution"
        return cls(action, status, target, requested, actual, error, sources, stopped, command_stopped)

    @classmethod
    def from_payload(cls, payload):
        # Historical receipts do not contain the explicit command-stop field.
        if set(payload) not in (set(cls.__dataclass_fields__), set(cls.__dataclass_fields__) - {"command_stopped"}):
            raise ValueError("Unreviewed action feedback fields.")
        return cls(**payload)

    def to_dict(self):
        return {"action": self.action, "execution_status": self.execution_status,
                "target_reached": self.target_reached, "requested": dict(self.requested),
                "estimated_motion": dict(self.estimated_motion), "observable_error": self.observable_error,
                "sources": dict(self.sources), "motion_stopped": self.motion_stopped,
                "command_stopped": self.command_stopped}

    @property
    def permits_next_action(self):
        return self.execution_status == "completed" and self.observable_error is None


@dataclass(frozen=True, slots=True)
class ActionHistoryEntry:
    action: str
    result_summary: str
    distance_m: float | None = None
    angle_deg: float | None = None

    def __post_init__(self):
        if self.action not in ROBOT_ACTIONS + TERMINAL_ATOMS or self.result_summary not in EXECUTION_STATUSES:
            raise ValueError("History requires a fixed action and sanitized execution status.")
        if self.distance_m is not None or self.angle_deg is not None:
            from worldharness.core.action_compiler import ParameterizedAction
            command = ParameterizedAction(self.action, self.distance_m, self.angle_deg)
            object.__setattr__(self, "distance_m", command.distance_m)
            object.__setattr__(self, "angle_deg", command.angle_deg)

    @classmethod
    def from_feedback(cls, feedback: AgentActionFeedback, *, command=None) -> ActionHistoryEntry:
        if command is None:
            return cls(feedback.action, feedback.execution_status)
        from worldharness.core.action_compiler import ParameterizedAction
        command = ParameterizedAction.from_payload(command, (feedback.action,))
        return cls(feedback.action, feedback.execution_status, command.distance_m, command.angle_deg)

    @classmethod
    def from_result(cls, result: dict) -> ActionHistoryEntry:
        return cls.from_feedback(AgentActionFeedback.from_result(result),
                                 command=result.get("command") if result.get("parameterized") else None)

    def to_dict(self):
        return {key: value for key, value in asdict(self).items() if value is not None}


def validate_macro_receipt(payload, *, command, capabilities, resolution, limits, feedback):
    """Validate aggregate metadata without permitting debug/child state to leak."""
    from worldharness.core.action_compiler import compile_action
    plan = compile_action(command, capabilities, resolution, limits)
    expected = {"command", "compilation", "execution", "duration_s", "physics_steps", "actual"}
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError("Unreviewed macro receipt fields.")
    if payload["command"] != plan.command.to_dict() or payload["compilation"] != plan.to_dict():
        raise ValueError("Macro receipt does not match the requested command and backend increments.")
    execution = payload["execution"]
    legacy_fields = {"planned_count", "executed_count", "remaining_count", "status", "completed"}
    accounting_fields = {"strategy", "equivalent_fixed_primitives", "actual_fixed_primitive_executions",
                         "metric_target_executions", "controller_env_steps"}
    strategy = execution.get("strategy", "primitive_replay") if isinstance(execution, dict) else None
    planned = 1 if strategy == "metric_target" else plan.repeat_count
    if (not isinstance(execution, dict)
            or set(execution) not in (legacy_fields, legacy_fields | accounting_fields)
            or strategy not in ("primitive_replay", "metric_target")
            or any(type(execution.get(key)) is not int for key in ("planned_count", "executed_count", "remaining_count"))
            or execution["planned_count"] != planned
            or not 0 <= execution["executed_count"] <= planned
            or execution["remaining_count"] != planned - execution["executed_count"]
            or execution["status"] not in EXECUTION_STATUSES
            or type(execution["completed"]) is not bool
            or execution["completed"] != (execution["status"] == "completed")
            or execution["completed"] and execution["remaining_count"] != 0):
        raise ValueError("Invalid macro execution accounting.")
    if "strategy" in execution:
        metric = strategy == "metric_target" and plan.effective_magnitude is not None
        if (execution["equivalent_fixed_primitives"] != plan.repeat_count
                or any(type(execution[key]) is not int or execution[key] < 0 for key in accounting_fields-{"strategy"})
                or execution["actual_fixed_primitive_executions"] != (0 if metric else execution["executed_count"])
                or execution["metric_target_executions"] != (execution["executed_count"] if metric else 0)):
            raise ValueError("Invalid strategy-specific execution accounting.")
    duration, physics = payload["duration_s"], payload["physics_steps"]
    if (isinstance(duration, bool) or not isinstance(duration, Real) or not np.isfinite(duration) or duration < 0
            or physics is not None and (type(physics) is not int or physics < 0)):
        raise ValueError("Invalid macro duration/physics accounting.")
    if "strategy" in execution and physics is not None and execution["controller_env_steps"] != physics:
        raise ValueError("Controller step accounting disagrees.")
    actual = _feedback_metrics(payload["actual"], strict=True)
    if (feedback.action != plan.command.action
            or dict(actual) != dict(feedback.estimated_motion)
            or feedback.execution_status not in ("unavailable", execution["status"])):
        raise ValueError("Macro feedback disagrees with the canonical observation projection.")
    return dict(payload, actual=dict(actual))


def freeze_rgb(rgb: np.ndarray) -> np.ndarray:
    array = np.asarray(rgb)
    if (array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3
            or min(array.shape[:2]) <= 0):
        raise ValueError("Agent RGB must be a nonempty uint8 H x W x 3 array.")
    # Immutable bytes own the snapshot; native sensors may reuse their buffers.
    return np.frombuffer(array.tobytes(), dtype=np.uint8).reshape(array.shape)


@dataclass(frozen=True, slots=True)
class InitialOverview:
    """One native reset-world RGB context image, never a live observation feed."""
    rgb: np.ndarray
    episode_id: str
    reset_id: str
    seed: int
    snapshot_id: int
    captured_at: str
    extent_xy_m: tuple[float, ...]
    image_right_world_xy: tuple[float, ...]
    image_up_world_xy: tuple[float, ...]
    robot_start_position_m: tuple[float, ...]
    robot_start_yaw_rad: float
    source: str = 'native_initial_overview_camera'
    role: str = 'initial_overview'
    frame: str = 'world'

    def __post_init__(self):
        if (not isinstance(self.episode_id, str) or not self.episode_id
                or not isinstance(self.reset_id, str) or not self.reset_id
                or type(self.seed) is not int or self.seed < 0
                or type(self.snapshot_id) is not int or self.snapshot_id < 1
                or self.role != 'initial_overview' or self.frame != 'world'
                or self.source != 'native_initial_overview_camera'):
            raise ValueError('Initial overview requires native reset and episode identity.')
        if datetime.fromisoformat(self.captured_at).tzinfo is None:
            raise ValueError('Initial overview requires a timezone-bound capture time.')
        for name, length in (('extent_xy_m', 4), ('image_right_world_xy', 2),
                             ('image_up_world_xy', 2), ('robot_start_position_m', 3)):
            object.__setattr__(self, name, _vector(getattr(self, name), length))
        xmin, ymin, xmax, ymax = self.extent_xy_m
        right, up = np.array(self.image_right_world_xy), np.array(self.image_up_world_xy)
        if (xmin >= xmax or ymin >= ymax or not np.isclose(np.linalg.norm(right), 1.)
                or not np.isclose(np.linalg.norm(up), 1.) or not np.isclose(right @ up, 0.)
                or isinstance(self.robot_start_yaw_rad, bool)
                or not isinstance(self.robot_start_yaw_rad, Real) or not np.isfinite(self.robot_start_yaw_rad)):
            raise ValueError('Initial overview requires finite extent, orthonormal orientation and robot start.')
        object.__setattr__(self, 'rgb', freeze_rgb(self.rgb))

    def metadata(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__ if name != 'rgb'}

    def validate_identity(self, identity):
        if (not isinstance(identity, Mapping) or any(getattr(self, key) != identity.get(key)
                for key in ('episode_id', 'reset_id', 'seed'))):
            raise ValueError('Initial overview belongs to a different reset, seed or episode.')


@dataclass(frozen=True, slots=True)
class PublicTaskEvent:
    """An explicitly public follow-up, separate from the immutable mission."""
    event_id: str
    kind: str
    text: str
    action_step: int
    snapshot_id: int

    def __post_init__(self):
        if (self.kind != 'history_followup'
                or any(not isinstance(value, str) or not value.strip() for value in (self.event_id, self.text))
                or type(self.action_step) is not int or self.action_step < 0
                or type(self.snapshot_id) is not int or self.snapshot_id < 1):
            raise ValueError('Public task events require a declared kind, text and observation boundary.')

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AgentObservation:
    task_text: str
    agentview_rgb: np.ndarray | None
    wrist_rgb: np.ndarray | None
    action_history: tuple[ActionHistoryEntry, ...]
    snapshot_id: int
    captured_at: str
    action_step: int
    action_boundary: bool
    robot_state: AgentRobotState | None = None
    last_action_feedback: AgentActionFeedback | None = None
    sensors: SensorReadings = field(default_factory=SensorReadings)
    perception: PerceptionEstimate | None = None
    observation_config: ObservationConfig = field(default_factory=ObservationConfig)
    additional_rgb: Mapping[str, np.ndarray] = field(default_factory=dict)
    camera_geometry: Mapping[str, CameraGeometry] = field(default_factory=dict)
    initial_overview: InitialOverview | None = None
    initial_overview_status: str = 'legacy_unavailable'
    public_task_events: tuple[PublicTaskEvent, ...] = ()
    _artifact_cache: object = field(default=None, init=False, repr=False, compare=False)
    _cache_serialization: bool = field(default=True, init=False, repr=False, compare=False)

    def __post_init__(self):
        events = tuple(PublicTaskEvent(**value) if isinstance(value, dict) else value
                       for value in self.public_task_events)
        if (any(type(value) is not PublicTaskEvent or value.action_step > self.action_step
                or value.snapshot_id > self.snapshot_id for value in events)
                or len({value.event_id for value in events}) != len(events)):
            raise ValueError('Public task events must be unique and originate at an existing boundary.')
        object.__setattr__(self, 'public_task_events', events)
        if (self.initial_overview_status not in ('legacy_unavailable', 'available', 'unavailable')
                or self.initial_overview is not None and type(self.initial_overview) is not InitialOverview
                or (self.initial_overview is not None) != (self.initial_overview_status == 'available')):
            raise ValueError('Initial overview status must match its typed immutable image.')
        if self.initial_overview is not None and self.initial_overview.snapshot_id > self.snapshot_id:
            raise ValueError('Initial overview cannot originate after the current snapshot.')
        if not isinstance(self.task_text, str) or not self.task_text.strip():
            raise ValueError("Agent task_text must be a nonempty string.")
        geometry = dict(self.camera_geometry)
        for name, calibration in geometry.items():
            if name not in ("agentview_rgb", "wrist_rgb") or type(calibration) is not CameraGeometry or calibration.name != name:
                raise ValueError("Only calibrated head/working-wrist robot geometry is allowed.")
            rgb = getattr(self, name)
            if rgb is None or calibration.image_size != (rgb.shape[1], rgb.shape[0]):
                raise ValueError("Camera geometry must match this snapshot's enabled native image.")
        object.__setattr__(self, "camera_geometry", MappingProxyType(geometry))
        if (type(self.snapshot_id) is not int or self.snapshot_id < 1
                or type(self.action_step) is not int or self.action_step < 0
                or type(self.action_boundary) is not bool):
            raise ValueError("Invalid observation acquisition metadata.")
        stamp = datetime.fromisoformat(self.captured_at)
        if stamp.tzinfo is None:
            raise ValueError("Observation timestamp must have a timezone.")
        if ((self.robot_state is not None and type(self.robot_state) is not AgentRobotState)
                or (self.last_action_feedback is not None and type(self.last_action_feedback) is not AgentActionFeedback)):
            raise ValueError("Agent robot state and feedback must use their allowlisted contracts.")
        if (type(self.observation_config) is not ObservationConfig or type(self.sensors) is not SensorReadings
                or (self.perception is not None and type(self.perception) is not PerceptionEstimate)):
            raise ValueError("Agent sensors and perception must use allowlisted contracts.")
        for name, rgb in (("head_depth_m", self.agentview_rgb), ("wrist_depth_m", self.wrist_rgb)):
            depth = getattr(self.sensors, name)
            if depth is not None and rgb is not None and depth.shape != rgb.shape[:2]:
                raise ValueError("RGB/depth must be aligned to the same native camera.")
        if self.perception is not None:
            available = {name for name in ("agentview_rgb", "wrist_rgb") if getattr(self, name) is not None} | {
                name for name, info in self.sensors.metadata().items() if info is not None}
            if (self.perception.snapshot_id != self.snapshot_id
                    or not set(self.perception.input_sensors).issubset(available)):
                raise ValueError("Perception must derive from this snapshot's available sensors.")
        history = tuple(self.action_history)
        if any(type(entry) is not ActionHistoryEntry for entry in history):
            raise ValueError("Agent history contains only ActionHistoryEntry values.")
        object.__setattr__(self, "action_history", history)
        for name in ("agentview_rgb", "wrist_rgb"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, freeze_rgb(getattr(self, name)))
        if not set(self.additional_rgb).issubset(ADDITIONAL_RGB_NAMES):
            raise ValueError("Only declared robot-mounted cameras may enter additional RGB inputs.")
        object.__setattr__(self, "additional_rgb", MappingProxyType({name: freeze_rgb(self.additional_rgb[name])
            for name in ADDITIONAL_RGB_NAMES if name in self.additional_rgb}))
        from worldharness.core.snapshot_artifacts import SnapshotArtifacts
        object.__setattr__(self, "_artifact_cache", SnapshotArtifacts(self))

    def rgb_images(self):
        overview = {'initial_overview_rgb': self.initial_overview.rgb} if self.initial_overview is not None else {}
        return {**overview, "agentview_rgb": self.agentview_rgb, "wrist_rgb": self.wrist_rgb, **self.additional_rgb}

    def metadata(self) -> dict:
        if self._cache_serialization:
            return self.artifacts().metadata()
        return self._metadata_uncached()

    def set_serialization_cache(self, enabled):
        object.__setattr__(self, "_cache_serialization", bool(enabled))

    def artifacts(self):
        if self._artifact_cache is None:
            from worldharness.core.snapshot_artifacts import SnapshotArtifacts
            object.__setattr__(self, "_artifact_cache", SnapshotArtifacts(self))
        return self._artifact_cache

    def _metadata_uncached(self):
        metadata = {
            "task_text": self.task_text, "snapshot_id": self.snapshot_id,
            "captured_at": self.captured_at, "action_step": self.action_step,
            "action_boundary": self.action_boundary,
            "action_history": [entry.to_dict() for entry in self.action_history],
            "robot_state": self.robot_state.to_dict() if self.robot_state is not None else None,
            "last_action_feedback": self.last_action_feedback.to_dict() if self.last_action_feedback is not None else None,
            "sensors": self.sensors.metadata(),
            "perception": self.perception.metadata() if self.perception is not None else None,
            "observation_config": self.observation_config.to_dict(),
            "camera_geometry": {name: geometry.to_dict() for name, geometry in self.camera_geometry.items()},
            "images": {name: {"shape": list(rgb.shape), "dtype": "uint8",
                              "transform": "identity",
                              "sha256": hashlib.sha256(rgb.tobytes()).hexdigest()} if rgb is not None else None
                       for name, rgb in self.rgb_images().items()},
        }
        if self.initial_overview_status != 'legacy_unavailable':
            metadata['initial_overview'] = {'required': True, 'status': self.initial_overview_status,
                'refresh_policy': 'frozen_at_episode_start',
                'capture': self.initial_overview.metadata() if self.initial_overview is not None else None}
        if self.public_task_events:
            metadata['public_task_events'] = [event.to_dict() for event in self.public_task_events]
        return metadata

    def require_initial_overview(self, identity=None):
        """Enforce the mandatory input at runtime while accepting legacy artifacts on read."""
        if self.initial_overview is None:
            raise ValueError('Required initial global overview is unavailable; episode input condition is invalid.')
        if (self.agentview_rgb is None or self.wrist_rgb is None
                or set(self.additional_rgb) != set(ADDITIONAL_RGB_NAMES)):
            raise ValueError('The initial overview condition retains all eight mounted RGB views.')
        if identity is not None:
            self.initial_overview.validate_identity(identity)
        return self.initial_overview

    def to_payload(self) -> dict:
        """One atomic HTTP bundle, including lossless images from this snapshot."""
        if self._cache_serialization:
            return self.artifacts().payload()
        payload = self.metadata()
        payload["sensors"] = self.sensors.to_payload()
        payload["perception"] = self.perception.to_payload() if self.perception is not None else None
        for name in payload["images"]:
            if payload["images"][name] is None:
                continue
            buffer = io.BytesIO()
            Image.fromarray(self.rgb_images()[name]).save(buffer, format="PNG")
            payload["images"][name]["png_base64"] = base64.b64encode(buffer.getvalue()).decode("ascii")
        return payload

    @classmethod
    def from_payload(cls, payload: dict) -> AgentObservation:
        """Fail closed if a transport adds unreviewed fields or modifies pixels."""
        expected = {"task_text", "snapshot_id", "captured_at", "action_step",
                    "action_boundary", "action_history", "images", "robot_state", "last_action_feedback", "sensors", "perception",
                    "observation_config"}
        image_names = set(payload["images"])
        if (set(payload) - {'camera_geometry', 'initial_overview', 'public_task_events'} != expected or not {"agentview_rgb", "wrist_rgb"}.issubset(image_names)
                or not image_names.issubset({"initial_overview_rgb", "agentview_rgb", "wrist_rgb", *ADDITIONAL_RGB_NAMES})):
            raise ValueError("Unexpected AgentObservation fields.")
        images, encoded_images = {}, {}
        for name, info in payload["images"].items():
            if info is None:
                images[name] = None
                continue
            if (set(info) != {"shape", "dtype", "transform", "sha256", "png_base64"}
                    or info["dtype"] != "uint8" or info["transform"] != "identity"):
                raise ValueError("Unexpected Agent image metadata/transform.")
            encoded_images[name] = base64.b64decode(info["png_base64"], validate=True)
            with Image.open(io.BytesIO(encoded_images[name])) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    raise ValueError("Agent images must be lossless RGB PNGs.")
                rgb = np.array(image)
            if (list(rgb.shape) != info["shape"]):
                raise ValueError("Agent image does not match its snapshot metadata.")
            images[name] = rgb
        history = tuple(ActionHistoryEntry(**entry) for entry in payload["action_history"])
        state = AgentRobotState.from_payload(payload["robot_state"]) if payload["robot_state"] is not None else None
        feedback = AgentActionFeedback.from_payload(payload["last_action_feedback"]) if payload["last_action_feedback"] is not None else None
        sensors = SensorReadings.from_payload(payload["sensors"])
        perception = PerceptionEstimate.from_payload(payload["perception"]) if payload["perception"] is not None else None
        config = ObservationConfig(**payload["observation_config"])
        extra = {name: images.pop(name) for name in ADDITIONAL_RGB_NAMES if name in images}
        if any(value is None for value in extra.values()):
            raise ValueError("Declared additional robot views need actual RGB images.")
        overview_info = payload.get('initial_overview')
        overview_rgb = images.pop('initial_overview_rgb', None)
        overview, overview_status = None, 'legacy_unavailable'
        if overview_info is not None:
            if (set(overview_info) != {'required', 'status', 'refresh_policy', 'capture'}
                    or overview_info['required'] is not True
                    or overview_info['refresh_policy'] != 'frozen_at_episode_start'
                    or overview_info['status'] not in ('available', 'unavailable')):
                raise ValueError('Unexpected initial overview metadata.')
            overview_status = overview_info['status']
            if overview_status == 'available':
                overview = InitialOverview(rgb=overview_rgb, **overview_info['capture'])
            elif overview_rgb is not None or overview_info['capture'] is not None:
                raise ValueError('Unavailable initial overview cannot carry an image.')
        elif overview_rgb is not None:
            raise ValueError('Initial overview image requires its reset-bound metadata.')
        observation = cls(**{key: payload[key] for key in expected - {"images", "action_history", "robot_state", "last_action_feedback", "sensors", "perception", "observation_config"}},
                   **images, additional_rgb=extra, action_history=history, robot_state=state, last_action_feedback=feedback,
                   sensors=sensors, perception=perception, observation_config=config,
                   camera_geometry={name: CameraGeometry.from_payload(item) for name, item in payload.get("camera_geometry", {}).items()},
                   initial_overview=overview, initial_overview_status=overview_status,
                   public_task_events=tuple(payload.get('public_task_events', ())))
        from worldharness.core.snapshot_artifacts import SnapshotArtifacts
        numeric = {name: base64.b64decode(info["npy_base64"], validate=True)
                   for name, info in payload["sensors"].items() if info is not None}
        object.__setattr__(observation, "_artifact_cache", SnapshotArtifacts(observation,
                                                                          rgb_png=encoded_images, numeric_npy=numeric))
        return observation

    def save(self, output: str | Path) -> Path:
        if self._cache_serialization:
            return self.artifacts().save(output)
        output = Path(output).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        metadata = self.metadata()
        metadata["sensors"] = self.sensors.save(output)
        metadata["perception"] = self.perception.save(output) if self.perception is not None else None
        for name, info in metadata["images"].items():
            if info is None:
                continue
            info["path"] = f"{name}.png"
            Image.fromarray(self.rgb_images()[name]).save(output / info["path"], format="PNG")
        path = output / "observation.json"
        path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path


@dataclass(frozen=True, slots=True)
class CameraSnapshot:
    """Canonical robot RGB plus an optional, explicitly separate debug scene view."""
    observation: AgentObservation
    scene_rgb: np.ndarray | None = None
    controller_state: ControllerState | None = None
    head_rgb: np.ndarray | None = None
    wrist_rgb: np.ndarray | None = None
    human_rgb: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        if self.scene_rgb is not None:
            object.__setattr__(self, "scene_rgb", freeze_rgb(self.scene_rgb))
        for name in ("head_rgb", "wrist_rgb"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, freeze_rgb(getattr(self, name)))
        object.__setattr__(self, "human_rgb", MappingProxyType({name: freeze_rgb(rgb)
                                                              for name, rgb in self.human_rgb.items()}))

    def rgb_views(self) -> dict[str, np.ndarray]:
        head = self.head_rgb if self.head_rgb is not None else self.observation.agentview_rgb
        wrist = self.wrist_rgb if self.wrist_rgb is not None else self.observation.wrist_rgb
        views = {name: value for name, value in (("head_rgb", head), ("wrist_rgb", wrist)) if value is not None}
        if self.scene_rgb is not None:
            views["scene_rgb"] = self.scene_rgb
        return views

    def human_views(self) -> dict[str, np.ndarray]:
        """User-only cameras, including native inputs disabled for the Agent."""
        keys = {"head_rgb": "head", "wrist_rgb": "wrist", "scene_rgb": "scene"}
        return dict({keys[name]: rgb for name, rgb in self.rgb_views().items()},
                    **{RGB_TO_VIEW[name]: rgb for name, rgb in self.observation.additional_rgb.items()}, **self.human_rgb)
