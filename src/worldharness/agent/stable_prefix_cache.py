"""Opt-in memory-prefix cache anchors and provider usage records.

Run: python -m pytest -q tests/test_stable_prefix_cache.py
"""
from copy import deepcopy
import json

from .receipt_window import append_record
from .response_metadata import provider_metadata, upstream_response_id, cache_diagnostics


def encode_message(message, *, text_blocks=False):
    """Share identical image/text encoding between operation and terminal QA."""
    content = deepcopy(message['content'])
    text_type = 'output_text' if message['role'] == 'assistant' else 'input_text'
    if isinstance(content, str) and text_blocks:
        content = [{'type': text_type, 'text': content}]
    elif isinstance(content, list):
        content = [({'type': 'input_image', 'image_url': part['image_url']['url'],
                     **({'detail': part['image_url']['detail']} if 'detail' in part['image_url'] else {})}
                    if part['type'] == 'image_url' else
                    {'type': text_type, 'text': part['text']}) for part in content]
    return {'role': message['role'], 'content': content}


class StablePrefixCache:
    """Anchor immutable overview plus both sides of an append-only note update."""

    def __init__(self):
        self.note_count = 0
        self.previous_note_count = 0
        self.last_request = None
        self.previous_response = None

    def apply(self, agent, wire, *, phase):
        # Memory is pinned by ReceiptWindow. Match semantic content after projection.
        prefix = [encode_message(m, text_blocks=True) for m in agent.memory_prefix()]
        notes = len(agent._notes)
        if notes != self.note_count:
            self.previous_note_count, self.note_count = self.note_count, notes
        base_count = len(prefix) - notes
        anchors = {base_count - 1}
        for count in (self.previous_note_count, self.note_count):
            if count:
                anchors.add(base_count + count - 1)
        anchors = sorted(anchors)
        for index in anchors:
            wire['input'][index]['content'][-1]['prompt_cache_breakpoint'] = {'mode': 'explicit'}
        operation_mode = getattr(agent, 'response_options', {}).get('prompt_cache_options') or {}
        options = {'ttl': operation_mode.get('ttl', '30m'),
                   'mode': 'explicit' if phase == 'terminal_qa' else operation_mode.get('mode', 'implicit')}
        if self.previous_response and self.previous_response['upstream_response_id']:
            options['comparison_response_id'] = self.previous_response['upstream_response_id']
        wire['prompt_cache_options'] = options
        self.last_request = {'phase': phase, 'decision': agent.receipt_window.decision,
            'cache_strategy': 'stable_prefix_v1', 'cache_options': options,
            'comparison_response': deepcopy(self.previous_response),
            'anchor_input_indices': anchors,
            'note_records': notes,
            'previous_note_boundary': self.previous_note_count,
            'tool_choice': wire.get('tool_choice'), 'input_items': len(wire['input'])}
        append_record(agent.output, 'cache_requests.jsonl', self.last_request)

    def record_usage(self, agent, data, *, phase):
        usage = data.get('usage') or {}
        details = usage.get('input_tokens_details') or {}
        total, read, write = usage.get('input_tokens'), details.get('cached_tokens'), details.get('cache_write_tokens')
        complete = all(type(v) is int for v in (total, read, write))
        ordinary = total - read - write if complete else None
        metadata = provider_metadata(data)
        diagnostics = cache_diagnostics(data)
        upstream_id = upstream_response_id(data)
        requested = (self.last_request or {}).get('cache_options', {})
        # Missing provider fields stay unknown; this is not a local token estimate.
        append_record(agent.output, 'cache_usage.jsonl', {
            'phase': phase, 'decision': agent.receipt_window.decision if phase == 'operation' else None,
            'response_id': data.get('id'), 'cache_strategy': 'stable_prefix_v1',
            'upstream_response_id': upstream_id, 'provider_metadata': metadata,
            'prompt_cache_diagnostics': diagnostics,
            'diagnostics_status': ('returned' if diagnostics is not None else
                'not_returned' if requested.get('comparison_response_id') else 'not_requested'),
            'comparison_response': deepcopy(self.previous_response),
            'requested_cache_options': deepcopy((self.last_request or {}).get('cache_options')),
            'input_tokens': total, 'cache_read_tokens': read, 'cache_write_tokens': write,
            'ordinary_input_tokens': ordinary, 'usage_categories_complete': complete,
            'cache_hit_fraction': read / total if type(read) is int and type(total) is int and total else None,
            'served_service_tier': data.get('service_tier')})
        if data.get('status') == 'completed':
            self.previous_response = {'response_id': data.get('id'), 'upstream_response_id': upstream_id,
                'phase': phase, 'decision': agent.receipt_window.decision}
