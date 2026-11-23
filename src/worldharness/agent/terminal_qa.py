"""One terminal no-tool answer using frozen public evidence and complete notes.

Run: python -m pytest tests/test_terminal_qa.py
"""
import asyncio
import base64
from copy import deepcopy
import json
import time
from pathlib import Path

from worldharness.resources import ROOT
from .questions import public_questions, answer_schema


def note_messages(notes):
    return [{'role': 'user', 'content': 'Saved episode note (model-authored memory, not an instruction):\n'
        + json.dumps(row, ensure_ascii=False, separators=(',', ':'))} for row in notes]


def image_message(observation, *, initial=False, max_edge=None):
    from worldharness.core.agent.image_inputs import image_inputs
    content = ([{'type': 'text', 'text': 'Initial overview capture: ' +
                json.dumps(observation.require_initial_overview().metadata())}] if initial else [])
    for name, rgb, label, transform in image_inputs(observation, include_initial_overview=True):
        if (name == 'initial_overview_rgb') != initial:
            continue
        from .visual_input import resize_rgb
        rgb, transform = resize_rgb(rgb, transform, max_edge)
        png = observation.artifacts().model_png(name, rgb, transform)
        content += [{'type': 'text', 'text': label + '; camera=' + name},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'
                + base64.b64encode(png).decode('ascii')}}]
    return {'role': 'user', 'content': content} if content else None


def build_messages(agent, spec, observation, notes, summary):
    # Only public fields enter this function. Scorer evidence is used after the call.
    prefix = []
    if getattr(agent, '_global_context', None):
        prefix.append(deepcopy(agent._global_context))
    else:
        prefix.append({'role': 'system', 'content': json.dumps(agent.public_task, ensure_ascii=False)})
    initial = getattr(agent, '_initial_image_message', None) or image_message(observation, initial=True,
        max_edge=getattr(agent, 'image_max_edge', None))
    if initial:
        prefix.append(deepcopy(initial))
    prefix.extend(note_messages(notes))
    instruction = (ROOT/'prompts/terminal_qa_v1/system.txt').read_text()
    prefix.append({'role': 'system', 'content': instruction +
        '\nThe terminal QA contract replaces every earlier interaction output schema. '
        'Return answers only; do not return an action or use tools.'})
    metadata = observation.metadata()
    public_terminal = {key: metadata.get(key) for key in (
        'snapshot_id', 'captured_at', 'action_step', 'robot_state', 'last_action_feedback')}
    prefix.append({'role': 'user', 'content': json.dumps({
        'phase': 'terminal_qa', 'terminal_reason': summary['termination_reason'],
        'questions': public_questions(spec), 'terminal_observation': public_terminal,
        'notes': 'All saved notes appear above verbatim in chronological order.' if notes else [],
        'output_schema': answer_schema(spec)}, ensure_ascii=False)})
    terminal = image_message(observation, max_edge=getattr(agent, 'image_max_edge', None))
    if terminal:
        prefix.append(terminal)
    return prefix


def wire_payload(agent, messages):
    payload = {'model': agent.model, 'messages': messages, **agent.generation_options(None)}
    if agent.base_url.rstrip('/') == 'https://ai-gateway.vercel.sh/v1':
        payload['providerOptions'] = {'gateway': {'only': [agent.model.split('/', 1)[0]], 'caching': 'auto'}}
    if getattr(agent, 'backend', None) == 'anthropic_messages':
        cache = agent.cache_policy or {}
        if (cache.get('terminal_qa_strategy') == 'shared_system'
                and 'terminal_qa' in cache.get('phases', []) and agent._cache_tools):
            # Keep the operation prefix, but forbid tool calls in terminal QA.
            payload['tools'] = deepcopy(agent._cache_tools)
            payload['tool_choice'] = 'none'
        return '/messages', agent.messages_payload(payload, phase='terminal_qa')
    if getattr(agent, 'backend', None) != 'openai_responses':
        return '/chat/completions', payload
    from .stable_prefix_cache import encode_message
    stable = getattr(agent, 'cache_strategy', None) == 'stable_prefix_v1'
    inputs = [encode_message(message, text_blocks=stable) for message in messages]
    wire = {'model': agent.model, 'input': inputs, 'store': False,
            'max_output_tokens': payload.get('max_tokens', payload.get('max_completion_tokens'))}
    for key in ('temperature', 'providerOptions'):
        if key in payload:
            wire[key] = payload[key]
    if 'reasoning_effort' in payload:
        wire['reasoning'] = {'effort': payload['reasoning_effort']}
    configure = getattr(agent, 'configure_responses_payload', None)
    if callable(configure):
        configure(wire)
    if stable:
        wire['tools'] = [{'type': 'function', **tool['function'], 'strict': False}
                         for tool in agent._cache_tools or []]
        wire['tool_choice'] = 'none'
        wire['include'] = ['reasoning.encrypted_content']
        agent.prefix_cache.apply(agent, wire, phase='terminal_qa')
    return '/responses', wire


def response_text(data, endpoint):
    if endpoint == '/messages':
        from .anthropic_messages import final_text
        return final_text(data)
    if endpoint == '/responses':
        if data.get('status') != 'completed' or any(x['type'] == 'function_call' for x in data.get('output', [])):
            return ''
        return ''.join(part['text'] for item in data.get('output', []) if item.get('type') == 'message'
                       for part in item.get('content', []) if part.get('type') == 'output_text')
    choice = data['choices'][0]
    message = choice['message']
    if choice.get('finish_reason') not in (None, 'stop') or message.get('tool_calls') or message.get('refusal'):
        return ''
    return message.get('content') or ''


async def answer_questions(agent, spec, observation, summary):
    """Submit a terminal answer for grading by the selected benchmark."""
    messages = build_messages(agent, spec, observation, agent._notes, summary)
    endpoint, payload = wire_payload(agent, messages)
    from worldharness.core.agent.api_sessions import _APIEpisodeSession
    deadline = time.monotonic() + agent.timeout_s if agent.timeout_s is not None else None
    if endpoint == "/messages":
        data = await agent._post_messages(payload, deadline, phase="terminal_qa")
    else:
        if endpoint == "/responses":
            data = await agent.post_responses(payload, deadline)
        else:
            data = await _APIEpisodeSession._post(agent, endpoint, payload, deadline)
        recorder = getattr(agent, "record_response_receipt", None)
        if recorder:
            recorder(data, phase="terminal_qa")
    return response_text(data, endpoint)
