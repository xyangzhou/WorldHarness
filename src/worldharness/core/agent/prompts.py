"""Dataset-neutral public prompts. Run: python -m pytest tests/test_dataset_interface.py.

A dataset may inject its own assembler into a model session. This default has no
benchmark resources, task files, phase rules or private evaluation access.
"""
from dataclasses import replace
import json
from .image_inputs import RGB_POLICY


class PromptAssembler:
    task_mode = 'physical'
    qa_protocol = None
    initial_overview_required = False

    def __init__(self, *, world_observation=True):
        self.plugins = {'world_observation': world_observation}

    def provenance(self):
        return {'prompt_schema': 'public_robot_session_v1', 'prompt_plugins': dict(self.plugins)}

    def build(self, request, public_task, episode_configuration, *, first_turn):
        request = replace(request, world_observation_log=self.plugins['world_observation'])
        resident = 'Use only supplied public observations and authorized robot actions. Return the requested decision schema.'
        payload = {'rgb_policy': RGB_POLICY, 'task': public_task, 'episode': episode_configuration,
                   'observation': request.sensor_inputs.metadata(),
                   'available_actions': request.available_actions,
                   'action_context': request.action_context, 'steps_remaining': request.steps_remaining,
                   'feedback': request.feedback, 'action_mode': request.action_mode,
                   'output_schema': request.structured_schema}
        return replace(request, resident_prompt=resident,
                       assembled_prompt=json.dumps(payload, ensure_ascii=False, allow_nan=False),
                       prompt_phase='episode_start' if first_turn else 'decision_step',
                       world_observation_log=self.plugins['world_observation'])
