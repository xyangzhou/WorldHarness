"""Responses wire adapter for shared policies. Run pytest tests/harness_integration/test_context_session.py."""
from copy import deepcopy

from worldharness.core.agent.api_sessions import _APIEpisodeSession
from worldharness.core.agent.decision import ModelError
from .context_session import ContextChatSession
from .response_metadata import provider_metadata, cache_diagnostics


class ResponsesContextSession(ContextChatSession):
    """Translate the shared message/tool loop without dropping native reasoning items."""

    backend = 'openai_responses'

    def __init__(self, *, text_verbosity=None, service_tier=None, prompt_cache_options=None, cache_strategy=None,
                 max_input_tokens=None, input_token_counting=None, input_overflow_policy=None,
                 gateway_transport='responses', **kwargs):
        self.gateway_transport = gateway_transport
        if text_verbosity not in (None, 'low', 'medium', 'high'):
            raise ValueError('text_verbosity must be low, medium or high.')
        from .receipt_window import ReceiptWindow
        self.cache_strategy = cache_strategy
        self._cache_tools = None
        from .stable_prefix_cache import StablePrefixCache
        self.prefix_cache = StablePrefixCache() if cache_strategy else None
        self.response_options = {'cache_strategy': cache_strategy, 'service_tier': service_tier, 'prompt_cache_options': deepcopy(prompt_cache_options),
            'max_input_tokens': max_input_tokens, 'input_token_counting': input_token_counting,
            'input_overflow_policy': input_overflow_policy}
        self.text_verbosity = text_verbosity
        super().__init__(**kwargs)
        self.receipt_window = ReceiptWindow(max_input_tokens, self.max_output_tokens)
        self._response_tool_items = {}
        self._response_final_items = {}

    def description(self):
        return {**super().description(), 'gateway_transport': self.gateway_transport, 'text_verbosity': self.text_verbosity, **self.response_options,
                'input_limit_semantics': 'receipt_driven_soft_target' if self.receipt_window.target else None}

    def provenance(self):
        return {**super().provenance(), 'gateway_transport': self.gateway_transport, 'text_verbosity': self.text_verbosity, **self.response_options,
                'input_limit_semantics': 'receipt_driven_soft_target' if self.receipt_window.target else None}

    def configure_responses_payload(self, wire):
        if self.text_verbosity is not None:
            wire.setdefault('text', {})['verbosity'] = self.text_verbosity
        for key in ('service_tier', 'prompt_cache_options'):
            if self.response_options[key] is not None:
                wire[key] = deepcopy(self.response_options[key])

    def record_response_receipt(self, data, *, phase):
        from .receipt_window import append_record
        actual = self.receipt_window.observe(data.get('usage'))
        if self.prefix_cache:
            self.prefix_cache.record_usage(self, data, phase=phase)
        target = self.receipt_window.target
        append_record(self.output, 'response_receipts.jsonl', {'phase': phase,
            'decision': self.receipt_window.decision if phase == 'operation' else None,
            'response_id': data.get('id'), 'requested_service_tier': self.response_options['service_tier'],
            'served_service_tier': data.get('service_tier'),
            'requested_cache_options': (deepcopy(self.prefix_cache.last_request['cache_options'])
                if self.prefix_cache and self.prefix_cache.last_request else self.response_options['prompt_cache_options']),
            'input_tokens': actual, 'target_input_tokens': target,
            'over_target': actual > target if actual is not None and target is not None else None,
            'usage': deepcopy(data.get('usage')), 'provider_metadata': provider_metadata(data),
            'prompt_cache_diagnostics': cache_diagnostics(data)})

    async def decide(self, request):
        self.receipt_window.start(request.decision_step)
        if self.recent_notes or self.state_only or self.history_text_turns is not None:
            self._response_tool_items.clear()
            self._response_final_items.clear()
        return await super().decide(request)

    @staticmethod
    def _call_key(message):
        return tuple(call['id'] for call in message.get('tool_calls', []))

    async def post_responses(self, wire, deadline):
        if self.gateway_transport == 'sdk_v4':
            from .gateway_sdk import post
            return await post(self, wire, deadline)
        return await _APIEpisodeSession._post(self, '/responses', wire, deadline)

    async def _send_payload(self, endpoint, payload, deadline):
        inputs, spans = [], []
        for index, message in enumerate(payload['messages']):
            start = len(inputs)
            role = message['role']
            if role == 'tool':
                inputs.append({'type': 'function_call_output', 'call_id': message['tool_call_id'],
                               'output': message['content']})
                spans.append((start, len(inputs)))
                continue
            key = self._call_key(message)
            if role == 'assistant' and key in self._response_tool_items:
                inputs.extend(deepcopy(self._response_tool_items[key]))
                spans.append((start, len(inputs)))
                continue
            saved = self._response_final_items.get(index)
            if role == 'assistant' and saved and saved[0] == message.get('content'):
                inputs.extend(deepcopy(saved[1]))
                spans.append((start, len(inputs)))
                continue
            from .stable_prefix_cache import encode_message
            if message.get('content') is not None:
                inputs.append(encode_message(message, text_blocks=bool(self.prefix_cache)))
            for call in message.get('tool_calls', []):
                inputs.append({'type': 'function_call', 'call_id': call['id'], **call['function']})
            spans.append((start, len(inputs)))
        wire = {'model': payload['model'], 'input': inputs, 'store': False,
                'include': ['reasoning.encrypted_content'],
                'max_output_tokens': payload.get('max_tokens', payload.get('max_completion_tokens')),
                'tools': [{'type': 'function', **tool['function'], 'strict': False}
                          for tool in payload.get('tools', [])]}
        if 'temperature' in payload:
            wire['temperature'] = payload['temperature']
        if 'reasoning_effort' in payload:
            wire['reasoning'] = {'effort': payload['reasoning_effort']}
        for key in ('tool_choice', 'parallel_tool_calls', 'providerOptions'):
            if key in payload:
                wire[key] = deepcopy(payload[key])
        if 'response_format' in payload:
            fmt = payload['response_format']
            wire['text'] = {'format': {'type': fmt['type'], **fmt.get('json_schema', {})}}
        self.configure_responses_payload(wire)
        if self.image_max_edge is not None:
            from .visual_input import resize_url
            for item in wire['input']:
                for part in item.get('content', []) if isinstance(item.get('content'), list) else []:
                    if part.get('type') == 'input_image':
                        part['image_url'] = resize_url(part['image_url'], self.image_max_edge)
        from .receipt_window import append_record
        groups = self.receipt_window.apply(wire, spans, payload['messages'],
            len(self.memory_prefix()), getattr(self, '_turn_start', 0))
        if self.receipt_window.target:
            append_record(self.output, 'context_window.jsonl', {'phase': 'operation',
                'decision': self.receipt_window.decision, 'target_input_tokens': self.receipt_window.target,
                'trigger_input_tokens': self.receipt_window.trigger, 'previous_actual_input_tokens': self.receipt_window.last_input,
                'newly_dropped_message_groups': groups, 'dropped_source_indices': sorted(self.receipt_window.dropped),
                'sent_input_items': len(wire['input']), 'hard_limit': False})
        if self.prefix_cache:
            self.prefix_cache.apply(self, wire, phase='operation')
        data = await self.post_responses(wire, deadline)
        self.record_response_receipt(data, phase='operation')
        if data.get('status') in ('failed', 'incomplete', 'cancelled', 'queued', 'in_progress'):
            raise ModelError('API model failed to complete a final reply.')
        output = data.get('output')
        if not isinstance(output, list):
            raise ModelError('API model returned invalid output items.')
        calls, texts = [], []
        for item in output:
            if item['type'] == 'function_call':
                calls.append({'id': item['call_id'], 'type': 'function',
                              'function': {'name': item['name'], 'arguments': item['arguments']}})
            elif item['type'] == 'message':
                if item.get('status') == 'incomplete' or item.get('role', 'assistant') != 'assistant':
                    raise ModelError('API model returned an incomplete message.')
                for part in item['content']:
                    if part['type'] == 'refusal':
                        raise ModelError('API model refused the decision.')
                    if part['type'] == 'output_text' and item.get('phase') != 'commentary':
                        texts.append(part['text'])
            elif item['type'] != 'reasoning':
                raise ModelError('API model attempted an unauthorized tool operation.')
        message = {'role': 'assistant', 'content': ''.join(texts) if texts else None}
        if calls:
            message['tool_calls'] = calls
            self._response_tool_items[self._call_key(message)] = deepcopy(output)
        else:
            self._response_final_items[len(payload['messages'])] = (message['content'], deepcopy(output))
        return {'choices': [{'message': message, 'finish_reason': 'tool_calls' if calls else 'stop'}],
                'usage': deepcopy(data.get('usage') or {}),
                'providerMetadata': provider_metadata(data)}
