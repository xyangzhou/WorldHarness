"""Drop unknown output keys before validation; run pytest tests/harness_integration/test_output_normalization.py."""
from copy import deepcopy
import json

from worldharness.core.agent.backends import structured_reply
from worldharness.core.agent.decision import ModelReply, final_text_only
from worldharness.agent.json_response import extract_json_object, PARSER_VERSION


def normalize_extra_fields(request, reply):
    """Project known schemas without coercing values or filling missing required fields."""
    original = reply.metadata.get('structured_output', {}).get('raw_output', reply.raw_text)
    try:
        payload, wrapper = extract_json_object(final_text_only(original), response_keys={'command', 'action'})
    except (ValueError, TypeError):
        return reply
    if not isinstance(payload, dict):
        return reply
    data = deepcopy(payload)
    ignored = []

    def project(obj, allowed, prefix):
        for key in list(obj):
            if key not in allowed:
                ignored.append(prefix + key)
                del obj[key]

    enveloped = 'command' in data
    if enveloped:
        project(data, request.structured_schema.get('properties', {}), '')
        command = data.get('command')
    else:
        command = data
    if isinstance(command, dict):
        action = command.get('action')
        schema = request.schema
        for branch in schema.get('anyOf', [schema]):
            properties = branch.get('properties', {})
            if action in properties.get('action', {}).get('enum', []):
                project(command, properties, 'command.' if enveloped else '')
                break
    if not ignored and wrapper == 'none':
        return reply
    sanitized = json.dumps(data, allow_nan=False)
    metadata = dict(reply.metadata)
    metadata.pop('structured_output', None)
    result = structured_reply(request, sanitized, metadata) if enveloped else ModelReply(sanitized, metadata)
    if 'structured_output' in result.metadata:
        result.metadata['structured_output'].update(raw_output=original, normalized_output=sanitized)
    return ModelReply(result.raw_text, {**result.metadata, 'output_normalization': {
        'original_raw_output': original, 'normalized_output': sanitized,
        'ignored_fields': ignored, 'response_wrapper': wrapper, 'parser_version': PARSER_VERSION,
        'policy': 'extract_json_ignore_unknown_fields_validate_known_values'}})
