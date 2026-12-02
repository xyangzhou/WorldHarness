"""Deterministic modular prompts. Use PromptAssembler with a DecisionInput and public task."""
from __future__ import annotations

from worldharness.resources import ROOT as WIA_RUNTIME_ROOT

from dataclasses import replace
import json
from pathlib import Path

from worldharness.core.action_compiler import MacroLimits, PrimitiveResolution, action_bounds
from worldharness.core.agent.depth_inputs import depth_access
from worldharness.core.agent.image_inputs import image_inputs, RGB_POLICY
from worldharness.agent.candidate_history import METADATA_KEYS
from worldharness.agent.wia_history_projection import NEUTRAL_INSTRUCTION
from worldharness.core.robot_cameras import ROBOT_CAMERA_LABELS

PROMPT_ROOT = WIA_RUNTIME_ROOT / "prompts"
COMPONENTS = frozenset(("core/identity.md", "core/perception.md", "core/robot_operation.md",
    "core/execution_feedback.md", "core/protection.md", "core/completion.md", "robots/r1.md", "actions/fixed.md",
    "actions/parameterized.md", "tools/native_depth.md", "phases/episode_start.md", "phases/decision_step.md"))
PLUGINS = {"world_observation": "plugins/world_observation.md"}
QA_COMPONENTS = {"core/identity.md": "qa/identity.md", "core/completion.md": "qa/completion.md"}
REACHABILITY_DEBUG_COMPONENT = "plugins/reachability_debug.md"


def describe(label, value):
    return label + ":\n" + json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


class PromptAssembler:
    def __init__(self, root=PROMPT_ROOT, *, world_observation=False, task_mode="physical", qa_protocol=None,
                 wia_history_condition="full", debug_reachability=False, cache_prefix_layout=False,
                 prompt_layout='legacy', measurement_decimals=None):
        self.cache_prefix_layout = cache_prefix_layout
        self.prompt_layout = prompt_layout
        self.measurement_decimals = measurement_decimals
        self.task_mode = task_mode
        self.wia_history_condition = wia_history_condition
        self.qa_protocol = qa_protocol
        self.qa_components = dict(QA_COMPONENTS)
        if qa_protocol is not None and qa_protocol.goal == "answer_and_place":
            self.qa_components["core/completion.md"] = "qa/answer_and_place_completion.md"
        self.root = Path(root).resolve()
        self.plugins = {"world_observation": bool(world_observation)}
        if debug_reachability:
            self.plugins["reachability_debug"] = True
        self.main = (self.root / "main.md").read_text(encoding="utf-8")
        self.components = {name: self._read(name) for name in sorted(COMPONENTS | set(PLUGINS.values()))}
        if debug_reachability:
            self.components[REACHABILITY_DEBUG_COMPONENT] = self._read(REACHABILITY_DEBUG_COMPONENT)
        if task_mode == "original_qa":
            self.components.update({name: self._read(name) for name in self.qa_components.values()})
        self.sections = {}
        phase = None
        for line in self.main.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                phase = line[1:-1]
                self.sections[phase] = []
            else:
                directive, _, name = line.partition(" ")
                self.sections[phase].append((directive, name))

    def _read(self, name):
        return (self.root / name).read_text(encoding="utf-8").strip()

    def render(self, phase, slots):
        # Slot contents are data, never re-parsed as template instructions.
        parts = []
        for directive, name in self.sections[phase]:
            if directive == "@plugin":
                if self.plugins[name]:
                    parts.append(self.components[PLUGINS[name]])
            else:
                component = self.qa_components.get(name, name) if self.task_mode == "original_qa" else name
                text = self.components[component] if directive == "@include" else slots[name]
                if not self.initial_overview_required and component == 'phases/episode_start.md' and directive == '@include':
                    text = text.replace('first decision of a new episode',
                        'first decision of a new Phase-2 diagnostic conversation within the existing physical episode', 1)
                parts.append(text)
        return "\n\n".join(parts)

    @property
    def initial_overview_required(self):
        return self.wia_history_condition == 'full'

    def provenance(self):
        return {"prompt_plugins": dict(self.plugins), "task_mode": self.task_mode}

    def _overview_instruction(self):
        if getattr(self, 'camera_policy', 'default') == 'all_mounted' and self.initial_overview_required:
            return ('Every decision attaches all eight current mounted RGB views. The initial global '
                    'overview is frozen at episode start and retained as initial context. '
                    'Camera names and geometry identify the views; depth tools use native pixel coordinates.')
        if self.initial_overview_required:
            return (RGB_POLICY + '\nEvery episode starts with one initial global RGB overview and all eight mounted cameras. Subsequent turns attach head, both wrists and rear chassis; the other four chassis views are available through read_rgb_camera. '
                    'The overview is frozen at the initialized reset world, with declared world orientation, extent and '
                    'robot-start context. It is retained as initial context and never refreshed into a live global view. '
                    'Use current mounted observations to assess subsequent changes.')
        return (RGB_POLICY + '\nDiagnostic Phase-2 history condition: historical channels and the frozen initial global overview are '
                'deliberately withheld, not a native capture failure. All eight mounted views are captured; subsequent turns attach four and offer the other four through read_rgb_camera, '
                'with current depth, calibration, proprioception and physical action limits unchanged. '
                'Any diagnostic historical facts are separate verbatim caller-supplied text; their factual accuracy '
                'is not independently verified and no target action or answer is inferred.')

    def task_text(self, public_task):
        if self.task_mode == 'original_qa':
            return public_task['objective']
        parts = [public_task['objective'].strip(),
                 'Physical success criteria: ' + public_task['success_criteria'].strip()]
        if public_task['constraints']:
            parts.append('Task constraints: ' + '; '.join(public_task['constraints']))
        return '\n\n'.join(parts)

    def build(self, request, public_task, episode_configuration, *, first_turn):
        request = replace(request, world_observation_log=self.plugins["world_observation"],
                          qa_response=self.qa_protocol is not None)
        if self.task_mode == 'physical' or self.qa_protocol is None:
            from .task_response import enable_task_response
            if ('survey_complete' in public_task['objective']
                    and not (request.action_context or {}).get('temporal_episode')
                    and not (request.action_context or {}).get('history_collection_survey_complete')):
                request = replace(request, action_context=dict(request.action_context or {},
                                  history_collection_survey_available=True))
            request = enable_task_response(request, public_task)
        elif (request.action_context or {}).get('observation_declarations_available'):
            from .observation_declarations import enable_declarations
            request = enable_declarations(request)
        obs, sensor = request.observation, request.sensor_inputs
        current, supplied = obs.metadata(), sensor.metadata()
        step = request.decision_step if request.decision_step is not None else obs.action_step + 1
        provenance = {"decision_step": step, "action_step": obs.action_step,
            "canonical_observation_id": obs.snapshot_id, "canonical_captured_at": obs.captured_at,
            "sensor_snapshot_id": sensor.snapshot_id, "captured_at": sensor.captured_at,
            "observation_condition": request.observation_condition,
            "sensor_is_frozen_initial": request.observation_condition == "initial_view_only",
            "initial_overview_required": self.initial_overview_required,
            "world_mode": episode_configuration["world_mode"],
            "world_advances_during_inference": episode_configuration["world_advances_during_inference"]}
        if not self.initial_overview_required:
            provenance.update(wia_history_condition=self.wia_history_condition,
                initial_overview_status='unavailable',
                initial_overview_reason='explicit_diagnostic_history_intervention',
                native_capture_failure=False, diagnostic_explanation=self._overview_instruction().strip())
        pose = sensor.robot_state.ee_pose if sensor.robot_state is not None else None
        control_pose = (pose.position_m, pose.quaternion_xyzw) if pose is not None else None
        sensor_data = {"provenance": provenance,
            "attached_images_in_order": [{"name": name, "label": label, "shape": list(pixels.shape),
                "transform": transform,
                "snapshot_id": (sensor.initial_overview.snapshot_id if name == 'initial_overview_rgb' else sensor.snapshot_id),
                "captured_at": (sensor.initial_overview.captured_at if name == 'initial_overview_rgb' else sensor.captured_at)}
                for name, pixels, label, transform in image_inputs(sensor,
                    include_initial_overview=first_turn or getattr(self, 'camera_policy', 'default') == 'all_mounted')
                if first_turn or name != 'initial_overview_rgb'],
            "images": supplied["images"], "sensors": supplied["sensors"],
            "observation_config": supplied["observation_config"], "perception": supplied["perception"],
            "initial_overview": supplied.get('initial_overview',
                {'required': True, 'status': 'unavailable', 'capture': None}),
            "public_task_events": supplied.get('public_task_events', []),
            "raw_metric_depth": depth_access(sensor), "camera_geometry": supplied["camera_geometry"],
            "camera_mounting_measurements": {name: geometry.mounting_measurements(control_pose)
                                             for name, geometry in sensor.camera_geometry.items()}}
        if not self.initial_overview_required:
            sensor_data['initial_overview'] = {'required': False, 'status': 'unavailable', 'capture': None,
                'reason': 'explicit_diagnostic_history_intervention', 'native_capture_failure': False,
                'refresh_policy': 'frozen_at_episode_start'}
        # Enabled non-depth sensor arrays remain measurements, not invented values.
        for name in ("lidar_points_m", "force_torque", "tactile"):
            value = getattr(sensor.sensors, name, None)
            if value is not None:
                sensor_data[name] = value.tolist()
        if sensor.perception is not None and sensor.perception.point_cloud_m is not None:
            sensor_data["perception_point_cloud_m"] = sensor.perception.point_cloud_m.tolist()
        context = dict(request.action_context or {})
        if context.get('simulation_clock') is not None:
            context['simulation_clock_semantics'] = (
                'Elapsed simulation seconds since this task episode started, sampled at the identified '
                'camera snapshot. Processing durations and the deadline use this same clock. '
                'It is not wall time or a live timer; the world may advance during inference. '
                'The timer does not report processing completion or task success.')
        if context.get('candidate_history_frames'):
            context['candidate_history_frames'] = [
                {key: frame[key] for key in METADATA_KEYS if key in frame}
                for frame in context['candidate_history_frames']
            ]
            sensor_data['attached_images_in_order'] = [{
                'name': f"candidate_history_{frame['index']:02}_agentview_rgb",
                'label': 'Historical native head camera frame from an authored event before the first decision',
                'shape': list(sensor.agentview_rgb.shape), 'transform': 'identity',
                'snapshot_id': frame['snapshot_id'], 'captured_at': frame['captured_at'],
                'simulation_time_s': frame['simulation_time_s']
            } for frame in context['candidate_history_frames']] + sensor_data['attached_images_in_order']
        capabilities = {"available_actions": list(request.available_actions), "action_mode": request.action_mode,
                        "action_context": context}
        if request.action_mode == "parameterized":
            setting = context["parameterized_actions"]
            capabilities["per_action_bounds"] = action_bounds(request.available_actions,
                PrimitiveResolution(**setting["resolution"]), MacroLimits(**setting["limits"]))
        output = {"response_schema": request.structured_schema, "validation_schema": request.schema,
                  "one_command": True, "retry_feedback": request.feedback}
        if self.cache_prefix_layout:
            output.pop("retry_feedback")
        output_text = describe("Exact structured output contract", output)
        if request.world_observation_log:
            output_text += ('\nReturn the single command and a world_observation string, together with all '
                            'other fields required by the exact schema above. '
                            'Only command executes robot motion. The observation is a public log, not memory or a success signal.')
            if (request.action_context or {}).get('terminal_qa_only'):
                output_text += ('\nUse answer=null throughout interaction. Final QA is a separate request after DONE or budget exhaustion. '
                    'Use arrived_rooms to report current room arrivals, and survey_complete=true with DONE only for a survey transition.')
            elif self.task_mode == 'physical':
                output_text += ('\nReturn the separate answer field shown in the schema. Use null when not submitting '
                    'an answer; otherwise use the requested option, or the object/question mapping required by the schema. '
                    'Only this field submits an answer. Answer-like text in world_observation does not submit an answer. '
                    'A non-null answer is recorded before this command; it does not itself declare DONE or certify success. '
                    'Use arrived_rooms for current room-arrival declarations and [] otherwise. '
                    'Use survey_complete=true with command DONE only to finish a requested survey and continue the task; '
                    'use false otherwise. Text markers in world_observation are never parsed as declarations.')
            if self.qa_protocol is not None:
                output_text += ('\nAlso return the original task answer, confidence and reasoning fields at the top level. '
                    'reasoning is a brief public explanation of observed evidence, not a deliberation trace. '
                    'Use unsure while uncertain. Confidence follows the original task rules. ')
                if self.qa_protocol.goal == "answer_and_place":
                    output_text += ('A recognized answer at the confidence threshold completes only the question subtask; '
                        'its proposed native motion still executes. Continue real pick-and-place. '
                        'DONE ends the combined attempt; report the selected container and actual placement outcome. ')
                else:
                    output_text += ('DONE corresponds to the original stop action; an unsure DONE does not conclude the task. '
                        'A recognized answer with confidence at or above the threshold stops BEFORE any proposed motion, '
                        'as in the original task. ')
                output_text += ('At the last budgeted decision no further motion is executed. '
                    'An extra nonmotion final selection is requested if no recognized answer was given.')
        elif self.task_mode == 'physical':
            output_text += ('\nReturn the declared command, answer, arrived_rooms and survey_complete fields. '
                'Use answer=null, arrived_rooms=[] and survey_complete=false when unused. '
                'A survey transition pairs survey_complete=true with command DONE and continues the task.')
        elif request.action_mode == "parameterized":
            output_text += '\nReturn {"command":{"action":ACTION,...required magnitude...}}. '
            output_text += 'GRASP, RELEASE, RIGHT_GRASP, RIGHT_RELEASE and DONE have only action inside command. No other fields.'
        else:
            output_text += '\nReturn {"action":ACTION} with no other fields.'
        if (request.action_context or {}).get('observation_declarations_available'):
            output_text += ('\nAlso return observed_objects: a list of {"label": "public object description", '
                '"camera": "camera name"}. Use [] when no queried object is identified. '
                'Report only queried anchors identified in current mounted RGB images actually supplied '
                'or retrieved with read_rgb_camera this turn. Use the object descriptions from the question; '
                'spaces and underscores are equivalent. '
                'The initial overview and recalled historical images do not count as a current encounter.')
        resident = self.render("resident", {"ROBOT_PROFILE": self.components["robots/r1.md"],
            "ACTION_INTERFACE": self.components[f"actions/{request.action_mode}.md"] +
                ("\n\nCurrent action capabilities and limits are supplied in the current decision message."
                 if self.cache_prefix_layout else "\n\n" + describe("Actual action capabilities", capabilities)),
            "PERCEPTION_TOOLS": (self.components["tools/native_depth.md"] if depth_access(sensor)["available"]
                                 else "No model tools are authorized; native depth is unavailable.")
                + self._overview_instruction()})
        debug_prompt = self.components.get(REACHABILITY_DEBUG_COMPONENT)
        if debug_prompt is not None:
            resident += "\n\n" + debug_prompt
        state = {"snapshot_id": obs.snapshot_id, "captured_at": obs.captured_at,
                 "robot_state": current["robot_state"], "action_history": current["action_history"]}
        if self.cache_prefix_layout:
            # Rebuild from current inputs: never freeze changing schemas or capabilities.
            recovery = capabilities['action_context'].pop('recovery', None)
            policy = {k: v for k, v in episode_configuration.items() if k != 'episode_id'}
            resident += '\n\n' + '\n\n'.join((
                describe('Public task', public_task), describe('Episode policy', policy)))
            phase = 'episode_start' if first_turn else 'decision_step'
            prompt = self.components[f'phases/{phase}.md'] + '\n\n' + '\n\n'.join((
                describe('Episode identity', episode_configuration['episode_id']),
                output_text, describe('Current action capabilities', capabilities),
                describe('Current action recovery context (action_context.recovery; null means absent)', recovery),
                describe('Authorized sensor observation', sensor_data),
                describe('Current measured robot state', state),
                describe('Last execution feedback', current['last_action_feedback']),
                describe('Output validation feedback', request.feedback),
                describe('Remaining decision budget', request.steps_remaining)))
            if self.task_mode == 'physical':
                prompt += (f"\nThis episode permits {episode_configuration['max_steps']} decisions; "
                    f"{request.steps_remaining} remain including this decision. "
                    "Use this budget, not a default from another benchmark or an earlier episode.")
            if self.prompt_layout == 'compact':
                from .compact_input import compact_prompt
                resident, prompt = compact_prompt(resident, prompt, measurement_decimals=self.measurement_decimals)
            return replace(request, assembled_prompt=prompt, resident_prompt=resident,
                           prompt_phase=phase, decision_step=step)
        if first_turn:
            task = {key: value for key, value in public_task.items() if key != "environment"}
            phase = "episode_start"
            fresh = self.render(phase, {"PUBLIC_TASK": describe("Public task", task),
                "PUBLIC_ENVIRONMENT": describe("Public environment", public_task["environment"]),
                "EPISODE_CONFIGURATION": describe("Episode policy", episode_configuration),
                "INITIAL_OBSERVATION": describe("Initial authorized sensor observation", sensor_data),
                "INITIAL_ROBOT_STATE": describe("Initial measured robot state and feedback",
                    dict(state, last_action_feedback=current["last_action_feedback"])), "OUTPUT_CONTRACT": output_text})
            prompt = resident + "\n\n" + fresh
        else:
            phase = "decision_step"
            prompt = self.render(phase, {"CURRENT_SENSOR_OBSERVATION": describe("Authorized sensor observation", sensor_data),
                "CURRENT_ROBOT_STATE": describe("Current measured robot state", state),
                "LAST_EXECUTION_FEEDBACK": describe("Last execution feedback", current["last_action_feedback"]),
                "CURRENT_ACTION_CAPABILITIES": describe("Current action capabilities", capabilities),
                "REMAINING_BUDGET": describe("Remaining decision budget", request.steps_remaining),
                "OBSERVATION_PROVENANCE": describe("Observation provenance and policies", provenance),
                "OUTPUT_CONTRACT": output_text})
            if debug_prompt is not None:
                prompt += "\n\n" + debug_prompt
        if self.task_mode == 'physical':
            prompt += ("\n\nPhysical completion contract (applies to this decision): "
                + self.components['core/completion.md']
                + f"\nThis episode permits {episode_configuration['max_steps']} decisions; "
                  f"{request.steps_remaining} remain including this decision. "
                  "Use this budget, not a default from another benchmark or an earlier episode.")
        return replace(request, assembled_prompt=prompt, resident_prompt=resident,
                       prompt_phase=phase, decision_step=step)
