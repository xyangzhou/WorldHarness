"""Pause a live benchmark without discarding processes or simulator state.

Run: python -m wia bench-control --output RUN --action pause|resume|status
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


ENVIRONMENT_KEY = 'WIA_BENCH_CONTROL_DIR'


def control_directory():
    value = os.environ.get(ENVIRONMENT_KEY)
    return Path(value) if value else None


def pause_requested():
    directory = control_directory()
    return directory is not None and (directory / 'pause.request').exists()


def write_state(role, status, **details):
    directory = control_directory()
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    record = {'pid': os.getpid(), 'role': role, 'status': status,
              'at': datetime.now(timezone.utc).isoformat(), **details}
    path = directory / f'{role}_{os.getpid()}.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)


async def wait_if_paused(boundary):
    """Wait only at a quiescent boundary; preserve the caller's stack and model reply."""
    if not pause_requested():
        return 0.
    started = time.monotonic()
    write_state('agent', 'paused', boundary=boundary)
    while pause_requested():
        await asyncio.sleep(.2)
    seconds = time.monotonic() - started
    write_state('agent', 'running', boundary=boundary, paused_seconds=seconds)
    return seconds


async def wait_for_request_release():
    """Allow scene initialization while holding a worker's outgoing model calls."""
    value = os.environ.get('WIA_BENCH_REQUEST_RELEASE_FILE')
    if not value or Path(value).exists():
        return 0.
    started = time.monotonic()
    while not Path(value).exists():
        if pause_requested():
            await wait_if_paused('before_api_request')
        else:
            write_state('agent', 'waiting_release', boundary='before_api_request', release_file=value)
        await asyncio.sleep(.2)
    write_state('agent', 'running', boundary='before_api_request')
    return time.monotonic() - started


def wait_queue():
    if not pause_requested():
        return
    write_state('queue', 'paused', boundary='before_claim')
    while pause_requested():
        time.sleep(.2)
    write_state('queue', 'running', boundary='before_claim')


def submit_control(output, action):
    """Request cooperative pause/resume; never send stop/kill signals to a process."""
    output = Path(output).expanduser().resolve()
    if not (output / 'bench_plan.json').is_file():
        raise ValueError('No benchmark plan exists in this output directory.')
    directory = output / 'control'
    directory.mkdir(exist_ok=True)
    marker = directory / 'pause.request'
    if action == 'pause':
        marker.touch(exist_ok=True)
    elif action == 'resume':
        marker.unlink(missing_ok=True)
    elif action != 'status':
        raise ValueError('Benchmark control accepts pause, resume or status.')
    states = []
    for path in sorted(directory.glob('*.json')):
        state = json.loads(path.read_text())
        try:
            os.kill(state['pid'], 0)
        except ProcessLookupError:
            continue
        states.append(state)
    return {'output': str(output), 'pause_requested': marker.exists(), 'components': states,
            'semantics': 'Live processes and GPUs retained. In-flight requests/actions finish before acknowledgement. '
                         'Resume preserves current decisions and notes; this is not crash or reboot recovery.'}
