"""Slide complete Responses input groups using observed usage, never local estimates.

Run: python -m pytest -q tests/test_receipt_window.py
"""
import json


class ReceiptWindow:
    def __init__(self, target, output_budget):
        self.target = target
        self.trigger = target - output_budget if target is not None else None
        self.last_input = None
        self.decision = None
        self.dropped = set()

    def start(self, decision):
        if self.decision != decision:
            self.decision = decision
            self.dropped.clear()

    def apply(self, wire, spans, messages, prefix_end, current_start):
        """Indices refer to immutable source messages, before Responses expansion."""
        if self.target is None:
            return []
        groups = []
        if prefix_end < current_start:
            groups.append(list(range(prefix_end, current_start)))
        starts = [i for i, m in enumerate(messages) if i > current_start
                  and m.get('role') == 'assistant' and m.get('tool_calls')]
        # Keep the latest complete tool exchange, including its native reasoning items.
        groups.extend(list(range(a, b)) for a, b in zip(starts, starts[1:]))
        newly = []
        if self.last_input is not None and self.last_input >= self.trigger:
            for group in groups:
                if not set(group) <= self.dropped:
                    newly.append(group)
                    self.dropped.update(group)
        excluded = {j for i in self.dropped if i < len(spans) for j in range(*spans[i])}
        wire['input'] = [item for i, item in enumerate(wire['input']) if i not in excluded]
        return newly

    def observe(self, usage):
        value = (usage or {}).get('input_tokens', (usage or {}).get('prompt_tokens'))
        if type(value) is int:
            self.last_input = value
        return value if type(value) is int else None


def append_record(output, filename, row):
    output.mkdir(parents=True, exist_ok=True)
    with (output / filename).open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
