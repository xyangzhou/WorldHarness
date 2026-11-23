"""Persistent public conversation. Run: python -m pytest tests/test_dataset_interface.py.

The canonical prompt assembler and episode runner retain ownership of task projection,
validation, sensor boundaries, control and scoring. No output repair is performed.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .backends import LocalHTTPAgent
from .decision import ModelError, final_text_only
from .image_inputs import image_inputs
from .prompts import PromptAssembler
from .trace_log import timestamp


class LocalHTTPEpisodeSession(LocalHTTPAgent):
    """Caller-supplied public prompts with explicit HTTP-owned multimodal conversation history."""

    def __init__(self, *, public_task, episode_configuration, output, assembler=None, **kwargs):
        super().__init__(structured_output=True, **kwargs)
        self.public_task = dict(public_task)
        self.episode_configuration = dict(episode_configuration)
        self.episode_id = episode_configuration['episode_id']
        self.output = Path(output)
        self.assembler = assembler or PromptAssembler()
        self.qa_protocol = self.assembler.qa_protocol
        self.turn_count = 0
        self.history = []
        self.started_at = self.ended_at = None
        self.sensor_ids, self.canonical_ids = [], []
        self._initial_overview_binding = None
        self.closed = False
        self.usage = {}
        self.transport_usage = {}
        self.usage_requests = self.usage_reported_requests = 0
        self.api_successes = self.api_failures = self.api_timeouts = self.api_retries = 0
        self.tokenization_calls = 0
        self.tool_counts = {key: Counter() for key in ('requested', 'executed', 'failed', 'rejected')}
        self._retry_deadline_extension = 0.

    async def _post(self, endpoint, payload, deadline):
        from .api_sessions import _APIEpisodeSession
        return await _APIEpisodeSession._post(self, endpoint, payload, deadline)

    @staticmethod
    def _add_usage(target, usage):
        from .api_sessions import _APIEpisodeSession
        _APIEpisodeSession._add_usage(target, usage)

    def record_tool_call(self, name, *, status='executed'):
        from .api_accounting import tool_call
        tool_call(self, name, status=status)

    def prepare_request(self, request):
        return self.assembler.build(request, self.public_task, self.episode_configuration,
                                    first_turn=self.turn_count == 0)

    def request_images(self, request):
        return image_inputs(request.sensor_inputs, include_initial_overview=self.turn_count == 0)

    def request_messages(self, request, content):
        if self.closed:
            raise ModelError('An ended local episode cannot be resumed.')
        if request.assembled_prompt is None:
            raise ModelError('Local declarative episodes require caller-supplied public prompts.')
        self.started_at = self.started_at or timestamp()
        if self._input_logger is not None:
            self._input_logger({'at': timestamp(), 'source': 'local_http_conversation_projection',
                'sensor_snapshot_id': request.sensor_inputs.snapshot_id,
                'canonical_observation_id': request.observation.snapshot_id,
                'current_image_names': [name for name, *_ in self.request_images(request)],
                'history_turns': self.turn_count, 'wire_message_count': len(self.history) + 1,
                'history_policy': 'full_no_truncation', 'status': 'prepared'})
        # Keep the entire actual public conversation, including invalid replies and retries.
        # No private summaries, pruning, hidden state or fabricated memory enter the model.
        return self.history + [{'role': 'user', 'content': content}]

    def generation_options(self, request):
        # Schema is supplied in the canonical prompt. Free decoding measures whether the
        # released action-token LoRA follows the new interface without forced JSON repair.
        return {'max_tokens': 1024, 'temperature': 0,
                'chat_template_kwargs': {'enable_thinking': False}}

    def completed_messages(self, request, messages, raw):
        self.history = messages + [{'role': 'assistant', 'content': final_text_only(raw)}]
        self.turn_count += 1
        self.sensor_ids.append(request.sensor_inputs.snapshot_id)
        self.canonical_ids.append(request.observation.snapshot_id)
        self._save()

    def description(self):
        return {**super().description(), 'session': 'local_http_persistent',
                'prompt_plugins': dict(self.assembler.plugins), 'guided_decoding': False,
                'max_output_tokens': 1024, 'history': 'complete_public_multimodal_conversation'}

    def provenance(self):
        from .api_accounting import accounting
        return {'request_accounting': accounting(self), 'transport_usage': self.transport_usage,
                'usage_coverage': {'attempted_requests': self.usage_requests, 'reported_requests': self.usage_reported_requests,
                    'unknown_usage_requests': self.usage_requests-self.usage_reported_requests}, 'episode_id': self.episode_id, 'backend': 'local_http',
                'session': 'local_http_persistent', 'model_name': self.model,
                'session_start_time': self.started_at, 'session_end_time': self.ended_at,
                'turns': self.turn_count, 'model_sensor_snapshot_ids': self.sensor_ids,
                'canonical_observation_ids': self.canonical_ids,
                'initial_overview_binding': self._initial_overview_binding,
                'history_policy': 'full_no_truncation', 'guided_decoding': False,
                **self.assembler.provenance()}

    def _save(self):
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / 'local_http_session.json').write_text(json.dumps(self.provenance(), indent=2) + '\n')

    async def close(self):
        self.closed = True
        self.ended_at = timestamp()
        self._save()
