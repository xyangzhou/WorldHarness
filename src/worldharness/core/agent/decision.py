"""One model decision over the canonical, nonprivileged observation contract."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from worldharness.core.action_units import DONE_ATOM
from worldharness.core.action_compiler import MacroLimits, PrimitiveResolution, parameterized_schema, action_bounds
from worldharness.core.observations import AgentObservation


@dataclass(frozen=True)
class DecisionInput:
    observation: AgentObservation
    available_actions: tuple[str, ...]
    feedback: str | None = None
    action_context: dict | None = None
    steps_remaining: int | None = None
    action_mode: str = "fixed"
    memory_mode: str = "none"
    public_memory: tuple[dict, ...] = ()
    observation_condition: str = "current"
    sensor_observation: AgentObservation | None = None
    previous_phase_observation: AgentObservation | None = None
    assembled_prompt: str | None = None
    resident_prompt: str | None = None
    prompt_phase: str | None = None
    decision_step: int | None = None
    world_observation_log: bool = False
    qa_response: bool = False

    def __post_init__(self):
        if self.action_mode not in ("fixed", "parameterized"):
            raise ValueError("Unknown Agent action mode.")
        if self.memory_mode not in ("none", "model_notes"):
            raise ValueError("Unknown public memory mode.")
        if self.observation_condition not in ("current", "initial_view_only"):
            raise ValueError("Unknown observation condition.")

    @property
    def sensor_inputs(self):
        return self.sensor_observation if self.sensor_observation is not None else self.observation

    @property
    def schema(self):
        if self.action_mode == "parameterized":
            limits = MacroLimits(**self.action_context["parameterized_actions"]["limits"])
            resolution = PrimitiveResolution(**self.action_context["parameterized_actions"]["resolution"])
            return parameterized_schema(self.available_actions, limits, resolution)
        return {"type": "object", "properties": {
            "action": {"type": "string", "enum": list(self.available_actions)}},
            "required": ["action"], "additionalProperties": False}

    @property
    def structured_schema(self):
        if self.world_observation_log:
            command = self.schema if self.action_mode == "fixed" else {"anyOf": self.schema["anyOf"]}
            properties = {"command": command,
                "world_observation": {"type": "string", "minLength": 1, "maxLength": 2048}}
            if self.qa_response:
                properties.update(answer={"type": "string"},
                    confidence={"type": "number", "minimum": 0, "maximum": 1},
                    reasoning={"type": "string", "minLength": 1, "maxLength": 2048})
            return {"type": "object", "properties": properties,
                    "required": list(properties), "additionalProperties": False}
        if self.memory_mode == "model_notes":
            command = self.schema if self.action_mode == "fixed" else {"anyOf": self.schema["anyOf"]}
            return {"type": "object", "properties": {"command": command,
                "memory_update": {"type": "string", "maxLength": 512}},
                "required": ["command", "memory_update"], "additionalProperties": False}
        if self.action_mode == "fixed":
            return self.schema
        # Strict provider schemas disallow root unions and require every field.
        # Keep the varying typed shapes under ONE command, without null fields.
        return {"type": "object", "properties": {"command": {"anyOf": self.schema["anyOf"]}},
                "required": ["command"], "additionalProperties": False}

    def structured_prompt(self):
        if self.assembled_prompt is not None:
            return self.assembled_prompt
        prompt = self.prompt()
        if self.action_mode == "parameterized" and self.memory_mode == "none":
            prompt += ('\nFor this structured-output transport ONLY, wrap the single command in command: '
                       '{"command":{"action":"BASE_RIGHT","distance_m":0.10}}. '
                       'Nonmotion example: {"command":{"action":"DONE"}}. '
                       'The adapter removes this envelope before command validation/execution. No other fields.')
        return prompt

    def prompt(self):
        if self.assembled_prompt is not None:
            return self.assembled_prompt
        return "\n".join(self._prompt_parts())

    def global_prompt(self, *, structured=False):
        """Application instructions, separated for logging without changing the wire prompt."""
        if self.resident_prompt is not None:
            return self.resident_prompt
        dynamic = ("Attached images,", "Task:", "Available actions:", "Fixed command increments",
                   "Actual primitive increments", "Remaining decision budget:", "Recent action history:",
                   "Current robot measurements:", "Last execution feedback:", "Sensor availability",
                   "Calibrated camera geometry:", "Camera mounting measurements:",
                   "Raw metric depth access:",
                   "Public observation notes:",
                   "Previous output was rejected")
        parts = [part for part in self._prompt_parts() if not part.startswith(dynamic)]
        if structured and self.action_mode == "parameterized":
            parts.append(self.structured_prompt()[len(self.prompt()) + 1:])
        return "\n".join(parts)

    def _prompt_parts(self):
        from .image_inputs import image_inputs
        from .depth_inputs import depth_access

        obs = self.observation
        sensor_obs = self.sensor_inputs
        metadata = obs.metadata()
        parts = [
            "Choose the next single fixed action for this robot from the current images.",
            "Every episode requires one initial global RGB overview plus all eight mounted robot cameras. "
            "The overview is frozen from the initialized reset world; use its declared orientation, extent and robot-start "
            "context. It never shows a refreshed live global state. Current mounted images remain the evidence for changes.",
            "When the task asks you to report an answer, include exactly one line ANSWER: followed by your answer in world_observation. "
            "Reporting an answer does not complete any requested physical placement or route.",
            "The wrist RGB image centre is the camera view centre, not the gripper grasp centre. "
            "Do not centre the target in the wrist image and assume the fingers are aligned. "
            "The wrist camera is offset and tilted relative to the fingers. "
            "Infer the grasp centre from the RGB, raw metric depth and camera mounting geometry, "
            "and check 3D alignment before closing.",
            "Attached images, in order: " + json.dumps([
                {"name": name, "label": label, "shape": list(rgb.shape), "transform": transform}
                for name, rgb, label, transform in image_inputs(sensor_obs)]),
            "BASE actions move/turn the mobile base; MV actions move the working end effector.",
            "FWD/BACK follow robot +X/-X, LEFT/RIGHT +Y/-Y, UP/DOWN +Z/-Z.",
            "Unprefixed MV/ROTATE/GRASP/RELEASE address the left arm. Enabled RIGHT_ variants address the right arm; right gripper commands have no magnitude. robot_state.right_arm contains right-hand readback. GRASP closes and RELEASE opens the selected gripper.",
            "Optional TRUNK_UP/DOWN raise/lower the upper body, both arms and head together by a fixed step.",
            "Use raw metric depth readings to distinguish a target below the hand from one ahead of it. "
            "Depth colour visualizations are for the human viewer only and are not model inputs.",
            "The wrist camera is tilted relative to the fingers. An object below the palm can appear above",
            "the fingertips in the image until the hand is lowered; image alignment alone is not 3D alignment.",
            "For a tabletop pickup, use the base to get within reach and the arm for small alignment and lowering.",
            f"{DONE_ATOM} ends your attempt; it does not certify task success.",
            "Return exactly one JSON object with only the action key. No parameters, plans or explanation.",
            "Task: " + obs.task_text,
            "Public task follow-ups: " + json.dumps(metadata.get('public_task_events', [])),
            "Available actions: " + json.dumps(self.available_actions),
            "Fixed command increments and frame: " + json.dumps(self.action_context),
            "Remaining decision budget: " + str(self.steps_remaining),
            "Recent action history: " + json.dumps(metadata["action_history"]),
            "Current robot measurements: " + json.dumps(metadata["robot_state"]),
            "Last execution feedback: " + json.dumps(metadata["last_action_feedback"]),
            "Sensor availability (RGB is unchanged; depth is native numeric data, not a colour image): "
            + json.dumps(sensor_obs.metadata()["sensors"]),
            "Raw metric depth access: " + json.dumps(depth_access(sensor_obs)),
        ]
        parts.append('Initial global overview input: ' + json.dumps(metadata.get('initial_overview',
            {'required': True, 'status': 'unavailable', 'capture': None})))
        if self.action_mode == "parameterized":
            parts[0] = "Choose the next single parameterized command for this robot from the current images."
            index = next(i for i, part in enumerate(parts) if part.startswith("Optional TRUNK_UP/DOWN"))
            parts[index] = "Optional TRUNK_UP/DOWN translate the upper body, both arms and head; specify distance_m."
            index = parts.index("Return exactly one JSON object with only the action key. No parameters, plans or explanation.")
            parts[index] = (
                'Return exactly one JSON command, e.g. {"action":"BASE_RIGHT","distance_m":0.10}. '
                'Translations (BASE/MV/TRUNK) require a finite positive distance_m in metres; '
                'base turns and optional wrist rotations require a finite positive angle_deg in degrees. '
                'GRASP, RELEASE, RIGHT_GRASP, RIGHT_RELEASE and DONE contain ONLY action. No batches, plans or explanations.')
            index = next(i for i, part in enumerate(parts) if part.startswith("Fixed command increments and frame:"))
            parts[index] = "Actual primitive increments, command limits and frame: " + json.dumps(self.action_context)
            parts.extend([
                "Each command is bounded by the advertised magnitude, primitive-count and duration limits.",
                "Execution rounds magnitude / actual primitive increment to the nearest integer, ties half up. "
                "Zero-step requests are rejected. Effective motion may differ from requested motion; never assume exact execution.",
                "Use larger distances for travel and smaller distances for alignment. Direction belongs in the action token.",
                "You receive one result and new observation after the FULL command, never between its primitives. "
                "A partial failure/cancellation stops remaining primitives and must not be automatically retried.",
                "Per-action request bounds (maximum already includes the primitive-count limit): "
                + json.dumps(action_bounds(self.available_actions,
                    PrimitiveResolution(**self.action_context["parameterized_actions"]["resolution"]),
                    MacroLimits(**self.action_context["parameterized_actions"]["limits"]))),
            ])
        parts.append("Execution feedback semantics: completed means the controller finished this command, not task success. "
            "For GRASP/RELEASE, target_reached refers to the finger motor close/open target, not object acquisition. "
            "gripper_closure_fraction is normalized motor closure: 0=fully open, 1=fully closed; it is not a holding probability. "
            "The two finger positions, calibrated open/closed widths, and measured width describe closure geometry only. "
            "Use these measurements together with RGB/depth to judge grasping yourself. "
            "Neither full closure nor a nonzero opening certifies holding the requested object.")
        if sensor_obs.camera_geometry:
            pose = sensor_obs.robot_state.ee_pose if sensor_obs.robot_state is not None else None
            control_pose = (pose.position_m, pose.quaternion_xyzw) if pose is not None else None
            parts.extend([
                "In the R1's usual downward-grasp pose, the wrist camera sits ahead of and above the grasp reference, "
                "looking down and back toward the fingers. It is not directly underneath the grasp reference. "
                "Use camera_offset_from_grasp_reference_base_m for the current offset in robot_base, and "
                "camera_to_end_effector for the calibrated wrist mount. The camera moves and rotates with the wrist.",
                "Camera optical axes are +X right, +Y down, +Z forward; depth is metric distance to the image plane (optical Z), not ray length. "
                "The wrist camera itself moves and rotates with the arm. No grasp-centre pixel cue or target judgement is supplied.",
                "Calibrated camera geometry: " + json.dumps({name: geometry.to_dict() for name, geometry in sensor_obs.camera_geometry.items()}),
                "Camera mounting measurements: " + json.dumps({name: geometry.mounting_measurements(control_pose)
                                                               for name, geometry in sensor_obs.camera_geometry.items()}),
            ])
        if self.feedback:
            parts.append("Previous output was rejected without execution: " + self.feedback)
        if self.observation_condition == "initial_view_only":
            parts.append("Experimental initial-view-only condition: supplied RGB, metric depth and camera geometry "
                         "are from the initial snapshot and never refreshed. They do not describe the current "
                         "robot viewpoint. Any supplied action history and proprioception are current.")
        if self.memory_mode == "model_notes":
            parts.append("Return an envelope with command and memory_update, e.g. "
                '{"command":{"action":"DONE"},"memory_update":"Near table inspected; target not seen."}. '
                "memory_update is an optional empty string or up to 512 characters of concise public observation "
                "notes, written by you from the supplied evidence: observed objects, inspected areas and remaining "
                "uncertainty. Do not include hidden reasoning or a reasoning trace. The latest four valid notes "
                "will be supplied next time. The command has exactly the previously described fields.")
            parts.append("Public observation notes: " + json.dumps(self.public_memory, ensure_ascii=False))
        return parts


@dataclass(frozen=True)
class ModelReply:
    raw_text: str
    metadata: dict = field(default_factory=dict)


class ModelError(RuntimeError):
    """Transport/runtime error; never contains a hidden reasoning payload."""


class DecisionAgent(Protocol):
    def description(self) -> dict: ...

    async def decide(self, request: DecisionInput) -> ModelReply: ...


def parse_action(raw_text: str, available_actions: tuple[str, ...]) -> str:
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON keys are not accepted.")
            result[key] = value
        return result

    try:
        output = json.loads(raw_text, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("Return exactly one JSON object containing action.") from error
    if not isinstance(output, dict) or set(output) != {"action"}:
        raise ValueError("Only the action field is accepted; no parameters or action batches.")
    action = output["action"]
    if not isinstance(action, str) or action not in available_actions:
        raise ValueError("Action must be one of: " + ", ".join(available_actions))
    return action


def final_text_only(text: str) -> str:
    # Some local reasoning models incorrectly place analysis in visible content.
    # Discard that response before any log is written; never save their thought text.
    if any(marker in text.lower() for marker in ("<think", "</think", "<analysis", "[analysis]")):
        raise ModelError("Model placed reasoning markup in final content; response discarded.")
    return text


def unpack_memory_decision(raw_text):
    """Separate command validity from public-note validity. Never invent a note."""
    from worldharness.core.action_compiler import unique_json_object
    try:
        payload = json.loads(raw_text, object_pairs_hook=unique_json_object)
    except (ValueError, TypeError) as error:
        raise ValueError("Return one command/memory_update JSON envelope.") from error
    if not isinstance(payload, dict) or set(payload) != {"command", "memory_update"} or not isinstance(payload["command"], dict):
        raise ValueError("Only command and memory_update fields are accepted.")
    note, error = payload["memory_update"], None
    if not isinstance(note, str) or len(note) > 512:
        note, error = None, "Public note must be a string of at most 512 characters; note discarded."
    elif any(marker in note.lower() for marker in ("<think", "</think", "<analysis", "[analysis]")):
        note, error = None, "Reasoning markup is not public observation memory; note discarded."
    return json.dumps(payload["command"], allow_nan=False), note, error
