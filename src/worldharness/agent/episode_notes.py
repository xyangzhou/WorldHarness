"""Persist decision note fields; verify with python -m pytest tests/harness_integration/test_vercel_history.py."""
import json

NOTE_WRITE_CHARACTERS = 128
from worldharness.resources import ROOT

NOTE_PROMPT = (ROOT / 'prompts/tools/episode_notes.md').read_text()


def save_note(session, text):
    """Save an accepted decision's optional note without a model/tool round trip."""
    session.output.mkdir(parents=True, exist_ok=True)
    requested = len(text)
    text = text[:max(0, NOTE_WRITE_CHARACTERS-session._note_chars)]
    truncated = len(text) < requested
    record = None
    if text:
        record = {'decision_step': session._current_decision_step, 'text': text}
        with (session.output / 'episode_notes.jsonl').open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        session._notes.append(record)
    session._note_chars += len(text)
    result = {'ok': True, 'note': record, 'remaining_write_characters': NOTE_WRITE_CHARACTERS-session._note_chars,
              'truncated': truncated, 'accepted_characters': len(text), 'requested_characters': requested, 'write_budget_characters': NOTE_WRITE_CHARACTERS,
              'decision_step': session._current_decision_step}
    if truncated:
        result['message'] = ('Note truncated to the remaining per-decision 128-character write budget. '
                             'Only the accepted text was saved; the next decision has a fresh 128-character budget.')
    with (session.output / 'note_writes.jsonl').open('a') as stream:
        stream.write(json.dumps(result, ensure_ascii=False) + '\n')
    return result
