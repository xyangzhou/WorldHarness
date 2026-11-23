"""Connect the chat policy to WorldLeague. Run worldleague eval TASK --harness worldharness:play."""

import json
import os
from pathlib import Path

import yaml


class Episode:
    """Implement the turn protocol while keeping memory across rejected model replies."""

    def __init__(self, policy, first_turn):
        self.policy = policy
        self.first_turn = first_turn
        policy.set_history(first_turn.history)

    def __iter__(self):
        return self

    def __next__(self):
        turn, self.first_turn = self.first_turn, None
        return self.send(turn)

    def send(self, turn):
        self.policy.set_request_recorder(turn.record_request)
        if turn.questions is not None:
            answer = self.policy.answer(turn.observation, turn.questions, turn.notes)
            raise StopIteration(answer)
        self.policy.set_feedback(turn.feedback)
        return self.policy.act(turn.observation, turn.actions, turn.notes)

    def close(self):
        self.policy.close()


def play(turn):
    """Start one episode using the endpoint configured in WORLDHARNESS_CONFIG."""
    from .chat_completions import ChatPolicy

    config = yaml.safe_load(Path(os.environ["WORLDHARNESS_CONFIG"]).read_text())
    output = os.environ.get("WORLDHARNESS_OUTPUT")
    if output:
        fields = ("model", "reasoning_effort", "temperature", "max_tokens")
        public = {key: config[key] for key in fields if key in config}
        (Path(output) / "policy.json").write_text(json.dumps(public, indent=2))
    policy = ChatPolicy(config, action_mode=turn.action_mode, output=output)
    return Episode(policy, turn)
