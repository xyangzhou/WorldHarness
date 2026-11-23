"""Preserve gateway Responses metadata and upstream cache diagnostics.

Run: python -m pytest -q tests/test_stable_prefix_cache.py
"""
from copy import deepcopy


def provider_metadata(data):
    """Accept both transport spellings, retaining fields from either mapping."""
    result = deepcopy(data.get('providerMetadata') or {})
    for provider, value in (data.get('provider_metadata') or {}).items():
        if isinstance(value, dict) and isinstance(result.get(provider), dict):
            result[provider].update(deepcopy(value))
        else:
            result[provider] = deepcopy(value)
    return result


def upstream_response_id(data):
    metadata = provider_metadata(data)
    candidates = [metadata.get('openai', {}).get('responseId')]
    routing = metadata.get('gateway', {}).get('routing', {})
    for model in reversed(routing.get('modelAttempts') or []):
        for attempt in reversed(model.get('providerAttempts') or []):
            if attempt.get('provider') == 'openai' and attempt.get('success'):
                candidates.append(attempt.get('providerResponseId'))
    candidates.append(data.get('id'))
    # Gateway generation IDs cannot identify an OpenAI diagnostic record.
    return next((value for value in candidates if isinstance(value, str) and value.startswith('resp_')), None)


def cache_diagnostics(data):
    openai = provider_metadata(data).get('openai', {})
    for source in (data, openai):
        for key in ('prompt_cache_diagnostics', 'promptCacheDiagnostics'):
            if source.get(key) is not None:
                return deepcopy(source[key])
    return None
