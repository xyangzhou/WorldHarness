"""Private HTTP and tool receipts. Validate with WIA tests/harness_integration/test_api_accounting.py."""
from collections import Counter
import json
import math

HTTP_500_RETRY_DELAYS_SECONDS = (5., 10., 30., 90., 240.)


def http500_retry_delay(consecutive_failures):
    return HTTP_500_RETRY_DELAYS_SECONDS[min(consecutive_failures - 1, len(HTTP_500_RETRY_DELAYS_SECONDS) - 1)]


def write_attempt(session, *, endpoint, attempt, status, seconds, usage=None, http_status=None):
    raw = usage if isinstance(usage, dict) else {}
    def token(*names):
        return next((raw[k] for k in names if type(raw.get(k)) is int), None)
    inp, out = token('input_tokens', 'prompt_tokens'), token('output_tokens', 'completion_tokens')
    details = raw.get('output_tokens_details') or raw.get('completion_tokens_details') or {}
    cached = (raw.get('input_tokens_details') or raw.get('prompt_tokens_details') or {}).get('cached_tokens', raw.get('cache_read_input_tokens'))
    cost = raw.get('cost')
    cost = cost if type(cost) in (int, float) and math.isfinite(cost) else None
    row = {'model': session.model, 'decision': session.turn_count + 1, 'endpoint': endpoint,
           'request_index': session.usage_requests, 'attempt': attempt, 'status': status, 'seconds': seconds, 'http_status': http_status,
           'input_tokens': inp, 'output_tokens': out,
           'total_tokens': token('total_tokens') if token('total_tokens') is not None else (inp + out if inp is not None and out is not None else None),
           'reasoning_tokens': details.get('reasoning_tokens'), 'cached_tokens': cached,
           'cost_usd': cost, 'cost_source': 'provider_receipt' if cost is not None else None,
           'raw_usage': raw}
    session.output.mkdir(parents=True, exist_ok=True)
    with (session.output/'api_usage.jsonl').open('a') as log:
        log.write(json.dumps(row, allow_nan=False) + '\n')


def tool_call(session, name, *, status):
    session.tool_counts[status][name] += 1
    session.output.mkdir(parents=True, exist_ok=True)
    with (session.output/'tool_calls.jsonl').open('a') as log:
        log.write(json.dumps({'decision': session.turn_count + 1, 'name': name, 'status': status}) + '\n')


def accounting(session):
    return {'model_calls': session.usage_requests, 'api_attempts': session.usage_requests,
            'api_successes': session.api_successes, 'api_failures': session.api_failures,
            'api_timeouts': session.api_timeouts, 'api_retries': session.api_retries,
            'tokenization_calls': session.tokenization_calls,
            'tool_calls': {status: {'total': sum(counts.values()), 'by_name': dict(counts)}
                           for status, counts in session.tool_counts.items()},
            'retry_policy': {'non_timeout_attempt_limit': 3, 'timeout_attempt_limit': 10,
                             'http_500_attempt_limit': None,
                             'http_500_retry_delays_seconds': list(HTTP_500_RETRY_DELAYS_SECONDS),
                             'http_500_retry_delay_after_schedule_seconds': HTTP_500_RETRY_DELAYS_SECONDS[-1],
                             'non_timeout_attempt_limit_excludes': [500],
                             'scope': 'same_model_request; separate_failure_counters'}}


def combine_accounting(accounts):
    """Sum phase counters while retaining unavailable native provider counts."""
    accounts = list(accounts)
    fields = ('model_calls', 'api_attempts', 'api_successes', 'api_failures', 'api_timeouts', 'api_retries')
    result = {key: sum(a[key] for a in accounts) if all(type(a.get(key)) is int for a in accounts) else None
              for key in fields}
    result['tool_calls'] = {}
    for status in ('requested', 'executed', 'failed', 'rejected'):
        counts = Counter()
        for account in accounts:
            counts.update(account.get('tool_calls', {}).get(status, {}).get('by_name', {}))
        result['tool_calls'][status] = {'total': sum(counts.values()), 'by_name': dict(counts)}
    return result
