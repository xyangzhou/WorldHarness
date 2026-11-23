"""Bounded temporal survey policy; run pytest tests/test_task_repair.py."""
from __future__ import annotations

def survey_action_allowed(action):
    token = action if isinstance(action, str) else getattr(action, 'action', None)
    if isinstance(action, dict):
        token = action.get('action')
    from worldharness.core.action_units import arm_primitive
    token = arm_primitive(token)
    return isinstance(token, str) and (token.startswith(('BASE_', 'TRUNK_')) or token == 'DONE')
