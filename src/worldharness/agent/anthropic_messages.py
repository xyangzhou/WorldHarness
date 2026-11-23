"""Native Messages transport via Vercel. Run: pytest tests/test_anthropic_messages.py."""
import asyncio
from copy import deepcopy
from dataclasses import replace
import json
import math
import time
import requests

from worldharness.core.agent.decision import ModelError
from .context_session import ContextChatSession
from .receipt_window import ReceiptWindow, append_record
from .response_metadata import provider_metadata


def normalize_usage(raw):
    usage = deepcopy(raw or {})
    if type(usage.get('input_tokens')) is int:
        ordinary = usage['input_tokens']
        usage['uncached_input_tokens'] = ordinary
        usage['input_tokens'] = ordinary + usage.get('cache_read_input_tokens', 0) + usage.get('cache_creation_input_tokens', 0)
        usage['input_tokens_details'] = {'cached_tokens': usage.get('cache_read_input_tokens', 0)}
        if type(usage.get('output_tokens')) is int:
            usage['total_tokens'] = usage['input_tokens'] + usage['output_tokens']
    details = usage.get('output_tokens_details') or {}
    if type(details.get('thinking_tokens')) is int:
        details.setdefault('reasoning_tokens', details['thinking_tokens'])
    return usage


def response_usage(data):
    usage = normalize_usage(data.get("usage"))
    cost = provider_metadata(data).get("gateway", {}).get("cost")
    if cost is not None:
        try:
            value = float(cost)
            if math.isfinite(value) and value >= 0:
                usage["cost"] = value
        except (TypeError, ValueError):
            pass
    return usage


def blocks(content):
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}] if content else []
    result = []
    for part in content or []:
        if part['type'] == 'text':
            result.append(deepcopy(part))
        elif part['type'] == 'image_url':
            url = part['image_url']['url']
            if url.startswith('data:'):
                head, data = url.split(',', 1)
                result.append({'type': 'image', 'source': {'type': 'base64',
                    'media_type': head[5:].split(';')[0], 'data': data}})
            else:
                result.append({'type': 'image', 'source': {'type': 'url', 'url': url}})
        else:
            raise ModelError('Unsupported Messages input content: ' + part['type'])
    return result


def final_text(data):
    if data.get('stop_reason') != 'end_turn' or any(b['type'] == 'tool_use' for b in data.get('content', [])):
        return ''
    return ''.join(b['text'] for b in data.get('content', []) if b['type'] == 'text')


class AnthropicMessagesSession(ContextChatSession):
    backend = 'anthropic_messages'
    log_prefix = 'anthropic'
    preserve_tool_schemas = True

    def __init__(self, *, max_input_tokens=None, input_token_counting=None, input_overflow_policy=None, gateway_routing=None, **kwargs):
        self.gateway_routing = deepcopy({'only': ['anthropic']} if gateway_routing is None else gateway_routing)
        super().__init__(**kwargs)
        if self.base_url.rstrip('/') != 'https://ai-gateway.vercel.sh/v1':
            raise ValueError('This Messages adapter currently requires the verified Vercel endpoint.')
        self.receipt_window = ReceiptWindow(max_input_tokens, self.max_output_tokens)
        self._native_calls = {}
        self._cache_tools = None
        self._binding_prefixes = {}
        self._binding_drop = False
        self._empty_response_retries = 0

    def description(self):
        from .depth_result_format import VERSION
        return {**super().description(), 'thinking': {'type': 'adaptive'}, 'gateway_routing': deepcopy(self.gateway_routing),
                'max_input_tokens': self.receipt_window.target, 'input_token_counting': 'provider_usage',
                'input_overflow_policy': 'slide_complete_groups', 'thinking_replay': 'within_decision_unchanged_prefix',
                'empty_response_retry_limit': 1, 'empty_response_retry_scope': 'per_decision',
                'empty_response_retry_policy': 'identical_payload_then_consume_step',
                'empty_max_tokens_policy': 'retry_once_then_consume_step_v1',
                'depth_tool_result_format': VERSION if self.prompt_layout == 'compact' else 'legacy'}

    def provenance(self):
        return {**super().provenance(), 'messages_options': self.description()}

    def prepare_request(self, request):
        request = super().prepare_request(request)
        if self.prompt_layout == 'compact':
            from .depth_result_format import INSTRUCTION
            request = replace(request, resident_prompt=request.resident_prompt + '\n' + INSTRUCTION)
            if self._global_context:
                self._global_context['content'] += '\n' + INSTRUCTION
        return request

    def _tool_result(self, snapshot, *, name, arguments, call_id):
        if self.prompt_layout != 'compact':
            return super()._tool_result(snapshot, name=name, arguments=arguments, call_id=call_id)
        from .depth_result_format import VERSION, definitions_from_prompt, format_depth_result
        logger, events = self._input_logger, []
        self._input_logger = events.append
        try:
            raw = super()._tool_result(snapshot, name=name, arguments=arguments, call_id=call_id)
        finally:
            self._input_logger = logger
        # Use only metadata present in the actual shared model prefix.
        definitions = definitions_from_prompt((self._global_context or {}).get('content', ''))
        text, removed = format_depth_result(json.loads(raw), definitions)
        append_record(self.output, 'depth_tool_returns.jsonl', {
            'decision': self.receipt_window.decision, 'tool': name, 'call_id': call_id,
            'format': VERSION, 'raw_result_json': raw, 'model_result_json': text,
            'metadata_fields_reused': removed, 'raw_characters': len(raw), 'model_characters': len(text)})
        if logger is not None:
            for event in events:
                logger({**event, 'result': json.loads(text), 'result_format': VERSION})
        return text

    async def decide(self, request):
        self._empty_response_retries = 0
        self._native_calls.clear()
        self._binding_prefixes.clear()
        self._binding_drop = False
        self.receipt_window.start(request.decision_step)
        return await super().decide(request)

    def _configure_transport_payload(self, payload):
        payload['providerOptions'] = {'gateway': {**deepcopy(self.gateway_routing),
            'caching': (self.cache_policy or {}).get('gateway_caching', 'off')}}

    def _validate_transport_response(self, payload, data):
        routing = provider_metadata(data).get('gateway', {}).get('routing', {})
        actual = routing.get('finalProvider')
        only = self.gateway_routing.get('only')
        if only is not None and actual is not None and actual not in only:
            raise ModelError('Gateway returned an unexpected provider.')
        if routing.get('canonicalSlug', self.model) != self.model:
            raise ModelError('Gateway returned an unexpected model.')

    def messages_payload(self, payload, *, phase='operation'):
        system, messages, spans = [], [], []
        for item in payload['messages']:
            start = len(messages)
            role = item['role']
            if role == 'system':
                # QA instructions are system-level too; QA is a new conversation.
                system.extend(blocks(item.get('content')))
            elif role == 'tool':
                messages.append({'role': 'user', 'content': [{'type': 'tool_result',
                    'tool_use_id': item['tool_call_id'], 'content': item['content']}]})
            else:
                key = tuple(c['id'] for c in item.get('tool_calls', []))
                content = deepcopy(self._native_calls[key]) if key in self._native_calls else blocks(item.get('content'))
                if key and key not in self._native_calls:
                    content.extend({'type': 'tool_use', 'id': c['id'], 'name': c['function']['name'],
                        'input': json.loads(c['function']['arguments'])} for c in item['tool_calls'])
                if content:
                    messages.append({'role': role, 'content': content})
            spans.append((start, len(messages)))
        tools = [{'name': t['function']['name'], 'description': t['function'].get('description', ''),
                  'input_schema': deepcopy(t['function']['parameters'])} for t in payload.get('tools', [])]
        wire = {'model': self.model, 'max_tokens': self.max_output_tokens, 'system': system,
                'messages': messages, 'thinking': {'type': 'adaptive'},
                'output_config': {'effort': self.reasoning_effort},
                'providerOptions': {'gateway': {**deepcopy(self.gateway_routing),
                    'caching': (self.cache_policy or {}).get('gateway_caching', 'off')}}}
        if tools:
            wire['tools'] = tools
            wire['tool_choice'] = {'type': payload.get('tool_choice', 'auto')}
        if phase == 'operation':
            projected = {'input': messages}
            dropped = self.receipt_window.apply(projected, spans, payload['messages'],
                len(self.memory_prefix()), getattr(self, '_turn_start', 0))
            wire['messages'] = projected['input']
            if dropped:
                # Let the provider invalidate bound blocks with its documented beta;
                # never edit or partially drop signed content locally.
                self._binding_drop = True
                self._binding_prefixes.clear()
                append_record(self.output, 'context_window.jsonl', {'decision': self.receipt_window.decision,
                    'dropped_groups': dropped, 'thinking_binding_policy': 'provider_drop_block'})
            # Reject silent changes before a signed block instead of sending bad signatures.
            for i, message in enumerate(wire['messages']):
                ids = tuple(b['id'] for b in message['content'] if b['type'] == 'tool_use')
                if ids in self._binding_prefixes and any(b['type'] == 'thinking' for b in message['content']):
                    prefix = {'system': system, 'tools': tools, 'messages': wire['messages'][:i]}
                    if prefix != self._binding_prefixes[ids]:
                        raise ModelError('Signed thinking prefix changed within the decision.')
        if phase == 'operation' and self._binding_drop:
            wire['thinking']['block_binding'] = {'prefix_mismatch_behavior': 'drop_block'}
        self.apply_cache(wire, phase=phase)
        return wire

    def apply_cache(self, wire, *, phase):
        cache = self.cache_policy or {}
        if cache.get('strategy') != 'anthropic_explicit' or phase not in cache.get('phases', ['operation', 'terminal_qa']):
            return
        if phase == 'terminal_qa' and cache.get('terminal_qa_strategy') == 'shared_system':
            # The appended QA system instruction and tool_choice change break
            # later prefixes. Read the operation system boundary only; do not
            # pay to create a one-shot QA/terminal-image cache.
            if wire.get('tools') and wire['system']:
                wire['system'][0]['cache_control'] = {'type': 'ephemeral', 'ttl': cache['ttl']}
            return
        targets = []
        anchors = cache.get('anchors', [])
        if 'system' in anchors and wire['system']:
            targets.append(wire['system'][-1])
        if 'overview' in anchors:
            for message in wire['messages']:
                if any(b['type'] == 'image' for b in message['content']):
                    targets.append(message['content'][-1])
                    break
        if 'notes' in anchors:
            notes = [b for m in wire['messages'] for b in m['content']
                     if b['type'] == 'text' and b['text'].startswith('Saved episode note')]
            if notes:
                targets.append(notes[-1])
        if 'turn_end' in anchors and phase == 'operation' and wire['messages']:
            targets.append(wire['messages'][-1]['content'][-1])
        unique = {id(b): b for b in targets}
        for block in unique.values():
            block['cache_control'] = {'type': 'ephemeral', 'ttl': cache['ttl']}

    def record_response_receipt(self, data, *, phase):
        self._validate_transport_response({}, data)
        raw = deepcopy(data.get('usage') or {})
        usage = response_usage(data)
        self.receipt_window.observe(usage)
        append_record(self.output, 'response_receipts.jsonl', {'phase': phase,
            'decision': self.receipt_window.decision if phase == 'operation' else None,
            'response_id': data.get('id'), 'stop_reason': data.get('stop_reason'),
            'usage': usage, 'raw_usage': raw, 'provider_metadata': provider_metadata(data),
            'input_transformations': data.get('input_transformations')})
        return usage

    async def _send_payload(self, endpoint, payload, deadline):
        wire = self.messages_payload(payload)
        data = await self._post_messages(wire, deadline)
        usage = response_usage(data)
        if (data.get('stop_reason') in ('end_turn', 'max_tokens')
                and not any(b.get('type') == 'tool_use' for b in data.get('content', []))
                and not ''.join(b.get('text', '') for b in data.get('content', []) if b.get('type') == 'text').strip()
                and self._empty_response_retries < 1):
            self._empty_response_retries += 1
            self.api_retries += 1
            append_record(self.output, 'empty_response_retries.jsonl', {
                'decision': self.receipt_window.decision, 'response_id': data.get('id'),
                'request_index': self.usage_requests, 'retry': 1, 'policy': 'identical_payload',
                'stop_reason': data.get('stop_reason')})
            data = await self._post_messages(wire, deadline)
            self._add_usage(usage, response_usage(data))
        content = data.get('content', [])
        calls = [b for b in content if b['type'] == 'tool_use']
        empty_truncated = (data.get('stop_reason') == 'max_tokens'
                           and not calls and not ''.join(b.get('text', '') for b in content if b.get('type') == 'text').strip())
        # Route exhausted thinking-only replies through the existing empty-decision path.
        # Preserve raw stop reasons and billing receipts; never execute partial tool calls.
        if data.get('stop_reason') not in ('end_turn', 'tool_use') and not empty_truncated:
            raise ModelError('Messages returned an incomplete or refused response: ' + str(data.get('stop_reason')))
        if bool(calls) != (data['stop_reason'] == 'tool_use'):
            raise ModelError('Messages tool content and stop reason disagree.')
        if any(b['type'] not in ('thinking', 'redacted_thinking', 'text', 'tool_use') for b in content):
            raise ModelError('Messages returned unsupported content.')
        message = {'role': 'assistant', 'content': ''.join(b['text'] for b in content if b['type'] == 'text') or None}
        if calls:
            key = tuple(b['id'] for b in calls)
            self._native_calls[key] = deepcopy(content)
            # Cache markers are transport annotations, never part of the binding comparison.
            prefix = deepcopy({k: wire.get(k, []) for k in ('system', 'tools', 'messages')})
            for b in prefix['system'] + [b for m in prefix['messages'] for b in m['content']]:
                b.pop('cache_control', None)
            self._binding_prefixes[key] = prefix
            message['tool_calls'] = [{'id': b['id'], 'type': 'function', 'function':
                {'name': b['name'], 'arguments': json.dumps(b['input'])}} for b in calls]
            for b in calls:
                self.record_tool_call(b['name'], status='requested')
        return {'choices': [{'message': message, 'finish_reason': 'tool_calls' if calls else 'stop'}],
                'usage': usage, 'providerMetadata': provider_metadata(data)}

    async def _post_messages(self, wire, deadline, *, phase="operation"):
        from worldharness.core.agent.api_accounting import write_attempt, http500_retry_delay
        failures = timeouts = attempt = server_failures = 0
        while True:
            self._retry_deadline_extension += await self.wait_for_operator()
            remaining = deadline + self._retry_deadline_extension - time.monotonic()
            if remaining <= 0:
                raise ModelError('Messages request timed out before dispatch.')
            attempt += 1
            self.usage_requests += 1
            started = time.monotonic()
            path = self.output / 'messages_wire'
            path.mkdir(parents=True, exist_ok=True)
            stem = f'{self.usage_requests:05d}'
            (path / (stem + '_request.json')).write_text(json.dumps(wire) + '\n')
            try:
                response = await asyncio.wait_for(asyncio.to_thread(requests.post,
                    self.base_url + '/messages', json=deepcopy(wire),
                    headers={'Authorization': 'Bearer ' + self.api_key, 'anthropic-version': '2023-06-01',
                        **({'anthropic-beta': 'thinking-binding-controls-2026-08-01'} if self._binding_drop else {})},
                    timeout=remaining), remaining)
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict) or data.get('error'):
                    raise ValueError('Invalid Messages response.')
            except (requests.RequestException, ValueError, asyncio.TimeoutError) as error:
                timed_out = isinstance(error, (requests.Timeout, asyncio.TimeoutError))
                code = getattr(getattr(error, 'response', None), 'status_code', None)
                timed_out = timed_out or code in (408, 504)
                self.api_failures += 1
                self.api_timeouts += int(timed_out)
                failures += int(not timed_out)
                timeouts += int(timed_out)
                write_attempt(self, endpoint='/messages', attempt=attempt,
                    status='timeout' if timed_out else 'error', seconds=time.monotonic()-started, http_status=code)
                # Preserve error evidence without authorization headers or credential values.
                body = getattr(getattr(error, 'response', None), 'text', '')
                if self.api_key:
                    body = body.replace(self.api_key, '[REDACTED]')
                (path / (stem + '_error.txt')).write_text(body[:16000])
                if code == 500:
                    failures -= 1
                    server_failures += 1
                    self.api_retries += 1
                    await asyncio.sleep(http500_retry_delay(server_failures))
                    self._retry_deadline_extension += time.monotonic() - started
                    continue
                server_failures = 0
                if code == 429 and await self.pause_on_rate_limit(
                        getattr(error, 'response', None), boundary='http_429_operation'):
                    failures -= 1
                    self.api_retries += 1
                    self._retry_deadline_extension += time.monotonic() - started
                    continue
                if code in (400, 401, 403, 404) or failures >= 3 or timeouts >= 10:
                    raise ModelError(f'Messages API failed: HTTP {code}. {body[:1000]}') from error
                self.api_retries += 1
                self._retry_deadline_extension += time.monotonic() - started
                continue
            (path / (stem + '_response.json')).write_text(json.dumps(data) + '\n')
            usage = self.record_response_receipt(data, phase=phase)
            self.api_successes += 1
            self.usage_reported_requests += int(bool(usage))
            self._add_usage(self.transport_usage, usage)
            write_attempt(self, endpoint='/messages', attempt=attempt, status='success',
                seconds=time.monotonic()-started, usage=usage, http_status=getattr(response, 'status_code', None))
            return data
