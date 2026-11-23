"""Pure, bounded compilation of one metric command into existing fixed tokens."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP
from numbers import Real
from typing import Mapping

from worldharness.core.action_interface import BackendCapabilities
from worldharness.core.action_units import BASE_ATOMS, DONE_ATOM, GRIPPER_ATOMS, MOVE_ATOMS, WRIST_ROTATION_ATOMS, TRUNK_ATOMS
from worldharness.core.action_units import arm_primitive


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not accepted.")
        result[key] = value
    return result


def magnitude_field(action):
    action = arm_primitive(action)
    if action in BASE_ATOMS[:4] + MOVE_ATOMS + TRUNK_ATOMS:
        return "distance_m"
    if action in BASE_ATOMS[4:] + WRIST_ROTATION_ATOMS:
        return "angle_deg"
    if action in GRIPPER_ATOMS + (DONE_ATOM,):
        return None
    raise ValueError("Unsupported parameterized action.")


def positive_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number; direction belongs in the action token.")
    return float(value)


@dataclass(frozen=True)
class ParameterizedAction:
    action: str
    distance_m: float | None = None
    angle_deg: float | None = None

    def __post_init__(self):
        field = magnitude_field(self.action)
        for name in ("distance_m", "angle_deg"):
            value = getattr(self, name)
            if name == field:
                object.__setattr__(self, name, positive_number(value, name))
            elif value is not None:
                raise ValueError(f"{self.action} does not accept {name}.")

    def to_dict(self):
        return {name: value for name, value in asdict(self).items() if value is not None}

    @classmethod
    def from_payload(cls, payload, available_actions):
        if not isinstance(payload, dict) or not isinstance(payload.get("action"), str):
            raise ValueError("Return one JSON command object containing action.")
        action = payload["action"]
        if action not in available_actions:
            raise ValueError("Action must be one of: " + ", ".join(available_actions))
        field = magnitude_field(action)
        if set(payload) != ({"action", field} if field else {"action"}):
            raise ValueError(f"{action} requires exactly " + (f"action and {field}." if field else "action; no magnitude."))
        return cls(**payload)

    @classmethod
    def parse(cls, raw_text, available_actions):
        try:
            payload = json.loads(raw_text, object_pairs_hook=unique_json_object)
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError("Return exactly one JSON command object.") from error
        return cls.from_payload(payload, available_actions)


@dataclass(frozen=True)
class PrimitiveResolution:
    """Actual constructed backend increments, never compiler calibration constants."""
    base_translation_m: float | None = None
    base_rotation_deg: float | None = None
    arm_translation_m: float | None = None
    arm_rotation_deg: float | None = None
    trunk_translation_m: float | None = None

    def __post_init__(self):
        for name, value in vars(self).items():
            if value is not None:
                object.__setattr__(self, name, positive_number(value, name))

    def step_for(self, action):
        action = arm_primitive(action)
        name = ("base_translation_m" if action in BASE_ATOMS[:4] else
                "base_rotation_deg" if action in BASE_ATOMS[4:] else
                "arm_translation_m" if action in MOVE_ATOMS else
                "arm_rotation_deg" if action in WRIST_ROTATION_ATOMS else
                "trunk_translation_m" if action in TRUNK_ATOMS else None)
        if name is None:
            return None
        step = getattr(self, name)
        if step is None:
            raise ValueError(f"Backend did not advertise the actual {name} increment.")
        return step

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class MacroLimits:
    max_translation_m: float = 1.2
    max_rotation_deg: float = 120.0
    max_primitives: int = 8
    max_duration_s: float | None = None
    max_arm_primitives: int | None = None
    max_trunk_primitives: int | None = None
    max_arm_duration_s: float | None = None
    max_trunk_duration_s: float | None = None

    def __post_init__(self):
        # Legacy wall-time settings remain loadable but cannot truncate native
        # execution. Simulated-time convergence belongs to the controller.
        for name in ('max_duration_s', 'max_arm_duration_s', 'max_trunk_duration_s'):
            object.__setattr__(self, name, None)
        for name in ("max_translation_m", "max_rotation_deg"):
            positive_number(getattr(self, name), name)
        if type(self.max_primitives) is not int or not 1 <= self.max_primitives <= 1024:
            raise ValueError("max_primitives must be an integer in [1, 1024].")
        for name in ("max_arm_primitives", "max_trunk_primitives"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or not 1 <= value <= 1024):
                raise ValueError(f"{name} must be an integer in [1, 1024] or None.")

    def primitive_cap_for(self, action):
        action = arm_primitive(action)
        override = (self.max_arm_primitives if action in MOVE_ATOMS else
                    self.max_trunk_primitives if action in TRUNK_ATOMS else None)
        return self.max_primitives if override is None else override

    def duration_for(self, action):
        return None

    @property
    def request_timeout_s(self):
        return None

    def to_dict(self):
        return {name: value for name, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class CompiledAction:
    command: ParameterizedAction
    primitive_token: str | None
    primitive_step: float | None
    repeat_count: int
    effective_magnitude: float | None
    quantization_error: float | None

    def to_dict(self):
        field = magnitude_field(self.command.action)
        data = {"primitive": self.primitive_token, "planned_count": self.repeat_count,
                "rounding": "nearest_half_up"}
        if field:
            suffix = "m" if field == "distance_m" else "deg"
            data.update({f"primitive_step_{suffix}": self.primitive_step,
                         f"effective_{field}": self.effective_magnitude,
                         f"quantization_error_{suffix}": self.quantization_error})
        return data


def compile_action(command: ParameterizedAction | Mapping, capabilities: BackendCapabilities,
                   resolution: PrimitiveResolution, limits: MacroLimits | None = None) -> CompiledAction:
    limits = limits or MacroLimits()
    available = capabilities.available_actions + (DONE_ATOM,)
    command = ParameterizedAction.from_payload(command.to_dict() if isinstance(command, ParameterizedAction)
                                              else command, available)
    field = magnitude_field(command.action)
    if field is None:
        return CompiledAction(command, None if command.action == DONE_ATOM else command.action,
                              None, 0 if command.action == DONE_ATOM else 1, None, None)
    requested = getattr(command, field)
    step = resolution.step_for(command.action)
    bound = command_bounds(command.action, resolution, limits)["maximum"]
    primitive_cap = limits.primitive_cap_for(command.action)
    if requested > bound:
        raise ValueError(f"{command.action} {field}={requested:g} exceeds its maximum {bound:g}; "
                         f"primitive step={step:g}, at most {primitive_cap} primitives. "
                         "Choose a smaller magnitude or use multiple separate decisions.")
    decimal_step, decimal_requested = Decimal(str(step)), Decimal(str(requested))
    count = int((decimal_requested / decimal_step).to_integral_value(rounding=ROUND_HALF_UP))
    if count == 0:
        raise ValueError("Motion quantizes to zero primitives; request a representable magnitude.")
    if count > primitive_cap:
        raise ValueError(f"Command requires {count} primitives; limit is {primitive_cap}.")
    effective = count * decimal_step
    return CompiledAction(command, command.action, step, count, float(effective),
                          float(effective - decimal_requested))


def command_bounds(action, resolution, limits):
    field = magnitude_field(action)
    if field is None:
        return {"magnitude_field": None}
    step = resolution.step_for(action)
    global_maximum = limits.max_translation_m if field == "distance_m" else limits.max_rotation_deg
    primitive_cap = limits.primitive_cap_for(action)
    maximum = float(min(Decimal(str(global_maximum)), Decimal(str(step)) * primitive_cap))
    return {"magnitude_field": field, "primitive_step": step, "minimum": step / 2,
            "maximum": maximum, "max_primitives": primitive_cap,
            "rounding": "nearest_half_up", "max_duration_s": limits.duration_for(action)}


def action_bounds(available_actions, resolution, limits):
    return {action: command_bounds(action, resolution, limits) for action in available_actions}


def parameterized_schema(available_actions, limits, resolution=None):
    """Disjoint typed shapes: nonmotion has no optional/null magnitude fields."""
    branches = []
    groups = {}
    for action in available_actions:
        field = magnitude_field(action)
        bounds = command_bounds(action, resolution, limits) if field and resolution is not None else {}
        maximum = bounds.get("maximum", limits.max_translation_m if field == "distance_m" else limits.max_rotation_deg)
        groups.setdefault((field, bounds.get("minimum"), maximum if field else None), []).append(action)
    for (field, minimum, maximum), actions in groups.items():
        properties = {"action": {"type": "string", "enum": actions}}
        if field:
            properties[field] = {"type": "number", "exclusiveMinimum": 0,
                                 "maximum": maximum}
            if minimum is not None:
                properties[field].pop("exclusiveMinimum")
                properties[field]["minimum"] = minimum
        branches.append({"type": "object", "properties": properties,
                         "required": list(properties), "additionalProperties": False})
    return {"type": "object", "anyOf": branches}
