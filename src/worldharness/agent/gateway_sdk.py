"""Vercel native SDK transport for the shared Responses tool loop.

Run: python -m pytest -q tests/test_gateway_sdk.py
"""
import asyncio
from copy import deepcopy
import json
import time

import requests

from worldharness.core.agent.decision import ModelError


def headers(model):
    return {'ai-gateway-protocol-version': '0.0.1',
            'ai-language-model-specification-version': '4',
            'ai-language-model-id': model, 'ai-language-model-streaming': 'false'}


def _part(part):
    if part['type'] in ('input_text', 'output_text'):
        result = {'type': 'text', 'text': part['text']}
    elif part['type'] == 'input_image':
        url = part['image_url']
        if url.startswith('data:'):
            prefix, data = url.split(',', 1)
            result = {'type': 'file', 'mediaType': prefix[5:].split(';')[0],
                      'data': {'type': 'data', 'data': data}}
        else:
            result = {'type': 'file', 'mediaType': 'image/png',
                      'data': {'type': 'url', 'url': url}}
        if part.get('detail'):
            result['providerOptions'] = {'openai': {'imageDetail': part['detail']}}
    else:
        raise ValueError('Unsupported SDK content part: ' + part['type'])
    if part.get('prompt_cache_breakpoint'):
        result.setdefault('providerOptions', {}).setdefault('openai', {})[
            'promptCacheBreakpoint'] = deepcopy(part['prompt_cache_breakpoint'])
    return result


def encode(wire):
    prompt, names = [], {}
    for item in wire['input']:
        kind = item.get('type')
        if kind == 'function_call':
            names[item['call_id']] = item['name']
        if '_sdk_part' in item:
            part = deepcopy(item['_sdk_part'])
            if 'providerMetadata' in part:
                part['providerOptions'] = part.pop('providerMetadata')
            prompt.append({'role': 'assistant', 'content': [part]})
        elif kind == 'function_call':
            prompt.append({'role': 'assistant', 'content': [{'type': 'tool-call',
                'toolCallId': item['call_id'], 'toolName': item['name'],
                'input': json.loads(item['arguments'])}]})
        elif kind == 'function_call_output':
            value = item['output']
            output = ({'type': 'text', 'value': value} if isinstance(value, str) else
                      {'type': 'content', 'value': [_part(p) for p in value]})
            prompt.append({'role': 'tool', 'content': [{'type': 'tool-result',
                'toolCallId': item['call_id'], 'toolName': names[item['call_id']],
                'output': output}]})
        elif kind == 'reasoning':
            options = {'reasoningEncryptedContent': item.get('encrypted_content')}
            if item.get('id'):
                options['itemId'] = item['id']
            prompt.append({'role': 'assistant', 'content': [{'type': 'reasoning',
                'text': '\n'.join(p.get('text', '') for p in item.get('summary', [])),
                'providerOptions': {'openai': options}}]})
        else:
            content = item['content']
            if isinstance(content, str):
                content = [{'type': 'input_text', 'text': content}]
            if item['role'] in ('system', 'developer'):
                message = {'role': 'system', 'content': ''.join(p['text'] for p in content)}
                markers = [p['prompt_cache_breakpoint'] for p in content if p.get('prompt_cache_breakpoint')]
                if markers:
                    message['providerOptions'] = {'openai': {'promptCacheBreakpoint': markers[-1]}}
            else:
                message = {'role': item['role'], 'content': [_part(p) for p in content]}
            prompt.append(message)
    # Consecutive assistant parts belong to the same native response.
    merged = []
    for message in prompt:
        if merged and message['role'] == merged[-1]['role'] == 'assistant':
            merged[-1]['content'].extend(message['content'])
        else:
            merged.append(message)
    options = deepcopy(wire.get('providerOptions', {}))
    native = options.setdefault('openai', {})
    for source, target in (('prompt_cache_options', 'promptCacheOptions'),
                           ('prompt_cache_key', 'promptCacheKey'), ('service_tier', 'serviceTier'),
                           ('store', 'store'), ('include', 'include'),
                           ('parallel_tool_calls', 'parallelToolCalls')):
        if source in wire:
            native[target] = deepcopy(wire[source])
    if wire.get('reasoning', {}).get('effort'):
        native['reasoningEffort'] = wire['reasoning']['effort']
    if wire.get('text', {}).get('verbosity'):
        native['textVerbosity'] = wire['text']['verbosity']
    result = {'prompt': merged, 'maxOutputTokens': wire['max_output_tokens'],
              'providerOptions': options,
              'tools': [{'type': 'function', 'name': t['name'],
                         'description': t.get('description', ''), 'inputSchema': t['parameters']}
                        for t in wire.get('tools', [])]}
    choice = wire.get('tool_choice', 'auto')
    result['toolChoice'] = ({'type': choice} if isinstance(choice, str) else
                            {'type': 'tool', 'toolName': choice['name']})
    if 'temperature' in wire:
        result['temperature'] = wire['temperature']
    fmt = wire.get('text', {}).get('format')
    if fmt:
        result['responseFormat'] = ({'type': 'json', 'schema': fmt['schema'],
            'name': fmt.get('name'), 'description': fmt.get('description')}
            if fmt['type'] == 'json_schema' else {'type': 'json'})
    return result


def decode(data):
    output = []
    for part in data.get('content', []):
        metadata = part.get('providerMetadata', {}).get('openai', {})
        if part['type'] == 'reasoning':
            item = {'type': 'reasoning', 'summary': [], '_sdk_part': deepcopy(part)}
            if metadata.get('itemId'):
                item['id'] = metadata['itemId']
            if metadata.get('reasoningEncryptedContent'):
                item['encrypted_content'] = metadata['reasoningEncryptedContent']
        elif part['type'] == 'tool-call':
            item = {'type': 'function_call', 'call_id': part['toolCallId'],
                    'name': part['toolName'], 'arguments': (part['input'] if isinstance(part['input'], str)
                        else json.dumps(part['input'])), '_sdk_part': deepcopy(part)}
        elif part['type'] == 'text':
            item = {'type': 'message', 'role': 'assistant', 'status': 'completed',
                    'content': [{'type': 'output_text', 'text': part['text']}],
                    '_sdk_part': deepcopy(part)}
            if metadata.get('phase'):
                item['phase'] = metadata['phase']
        else:
            raise ModelError('Unsupported Gateway output part: ' + part['type'])
        output.append(item)
    metadata = data.get('providerMetadata', {})
    reason = (data.get('finishReason') or {}).get('unified')
    usage = deepcopy(data.get('usage', {}).get('raw', {}))
    cost = metadata.get('gateway', {}).get('cost')
    if cost is not None:
        usage['cost'] = float(cost)
    return {'id': metadata.get('openai', {}).get('responseId'),
            'status': 'completed' if reason in ('stop', 'tool-calls') else 'incomplete',
            'output': output, 'usage': usage,
            'providerMetadata': metadata, 'service_tier': metadata.get('openai', {}).get('serviceTier'),
            'gateway_finish_reason': reason}


async def post(agent, wire, deadline):
    """Send SDK requests with the existing episode accounting and retry semantics."""
    from worldharness.core.agent.api_accounting import write_attempt, tool_call, http500_retry_delay
    payload = encode(wire)
    url = agent.base_url.removesuffix('/v1') + '/v4/ai/language-model'
    request_headers = {**headers(agent.model), 'Authorization': 'Bearer ' + agent.api_key}
    failures = timeouts = attempt = server_failures = 0
    while True:
        agent._retry_deadline_extension += await agent.wait_for_operator()
        remaining = deadline + agent._retry_deadline_extension - time.monotonic()
        if remaining <= 0:
            raise ModelError('API model request timed out before dispatch.')
        attempt += 1
        agent.usage_requests += 1
        started = time.monotonic()
        try:
            response = await asyncio.to_thread(requests.post, url, json=payload,
                headers=request_headers, timeout=remaining)
            response.raise_for_status()
            raw = response.json()
            if raw.get('error'):
                raise ValueError(str(raw['error']))
            data = decode(raw)
        except (requests.RequestException, ValueError) as cause:
            code = getattr(getattr(cause, 'response', None), 'status_code', None)
            timed_out = isinstance(cause, requests.Timeout) or code in (408, 504)
            agent.api_failures += 1
            agent.api_timeouts += int(timed_out)
            write_attempt(agent, endpoint='/v4/ai/language-model', attempt=attempt,
                status='timeout' if timed_out else 'error', seconds=time.monotonic()-started,
                http_status=code)
            if code == 500:
                server_failures += 1
                await asyncio.sleep(http500_retry_delay(server_failures))
            elif code == 429 and await agent.pause_on_rate_limit(
                    getattr(cause, 'response', None), boundary='http_429_operation'):
                pass
            else:
                failures += int(not timed_out)
                timeouts += int(timed_out)
                if failures >= 3 or timeouts >= 10:
                    raise ModelError('API model request retry limit reached (SDK transport).') from cause
            agent.api_retries += 1
            agent._retry_deadline_extension += time.monotonic()-started
            continue
        agent.api_successes += 1
        if data['usage']:
            agent.usage_reported_requests += 1
            agent._add_usage(agent.transport_usage, data['usage'])
        write_attempt(agent, endpoint='/v4/ai/language-model', attempt=attempt, status='success',
            seconds=time.monotonic()-started, usage=data['usage'], http_status=response.status_code)
        for item in data['output']:
            if item['type'] == 'function_call':
                tool_call(agent, item['name'], status='requested')
        return data
