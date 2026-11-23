"""Parse robot HTTP step requests. Used by the R1 web server."""
from __future__ import annotations
import re
from typing import Any, Optional
from worldharness.core.action_units import GRASP_ATOM, RELEASE_ATOM, GRIPPER_ATOMS
STAY_TOKEN = "STAY"

GRIPPER_TOKENS = GRIPPER_ATOMS

#: How many executed tokens the UI history strip keeps.
HISTORY_LEN = 12

#: Single-letter aliases accepted by the command box and the API. They ARE the keyboard
#: keys, so "w*3 a g" is exactly the typed form of pressing 3-W, then A, then G.
KEY_ALIASES = {
    "W": "MV_FWD",
    "S": "MV_BACK",
    "A": "MV_LEFT",
    "D": "MV_RIGHT",
    "Q": "MV_UP",
    "E": "MV_DOWN",
    "Z": "ROTATE_CCW",
    "X": "ROTATE_CW",
    "G": GRASP_ATOM,
    "R": RELEASE_ATOM,
}

#: Upper bound on a single ``*N`` repeat. The per-request cap (MAX_BATCH_TOKENS in
#: server.py) still applies to the whole expanded sequence.
MAX_REPEAT = 64

# "MV_FWD", "MV_FWD*3", "w", "w*3" -- a name with an optional repeat count.
_TOKEN_RE = re.compile(r"^([A-Z_]+)(?:\*([0-9]+))?$")
# "L:" / "R:" -- an arm prefix, glued to its token ("L:MV_FWD") or standing alone.
_ARM_RE = re.compile(r"^([LR]):(.*)$")

def expand_tokens(parts: list) -> tuple:
    """Resolve aliases and ``*N`` repeats in a list of raw words -> ``(tokens, error)``.

    ``MV_FWD*3`` -> three MV_FWD; ``w`` -> MV_FWD; ``g`` -> GRASP. Case-insensitive.
    ``error`` is ``(status, message)`` or None. Nothing is checked against the token
    vocabulary here -- that happens once, centrally, in :func:`parse_step_request`.
    """
    out: list = []
    for part in parts:
        word = part.strip().upper()
        if not word:
            continue
        m = _TOKEN_RE.match(word)
        if not m:
            return None, (400, f"cannot parse '{part}'; expected NAME or NAME*N (e.g. MV_FWD*3)")
        name, count_s = m.group(1), m.group(2)
        name = KEY_ALIASES.get(name, name)
        count = int(count_s) if count_s else 1
        if count < 1 or count > MAX_REPEAT:
            return None, (400, f"repeat count in '{part}' must be 1..{MAX_REPEAT}")
        out.extend([name] * count)
    return out, None


def _split_words(value: Any) -> Optional[list]:
    """Flatten a token string / list of token strings into raw words (comma or space sep)."""
    if value is None:
        return []
    if isinstance(value, str):
        return value.replace(",", " ").split()
    if isinstance(value, (list, tuple)):
        out: list = []
        for v in value:
            if not isinstance(v, str):
                return None
            out.extend(v.replace(",", " ").split())
        return out
    return None


def _as_token_list(value: Any) -> tuple:
    """``_split_words`` + alias/repeat expansion -> ``(tokens, error)``."""
    words = _split_words(value)
    if words is None:
        return None, (400, "expected a token string or a list of token strings")
    return expand_tokens(words)


def parse_command_text(text: str) -> tuple:
    """Parse one command-box line -> ``(body, error)``, where ``body`` is a /api/step body.

    Grammar (case-insensitive, comma or whitespace separated):

        MV_FWD MV_FWD GRASP          full token names
        MV_FWD*3 MV_LEFT GRASP       repeat syntax
        w*3 a g                      single-letter aliases (i.e. the keyboard keys)
        L:MV_FWD*2 R:STAY            the dual-arm commit shape (right must be STAY here)

    Returns ``{"tokens": [...]}`` or ``{"left": [...], "right": [...]}``. The arm rules and
    the token vocabulary are enforced afterwards by :func:`parse_step_request`, so there
    is exactly one gate no matter which entry point was used.
    """
    words = (text or "").replace(",", " ").split()
    if not words:
        return None, (400, "empty command")

    if not any(_ARM_RE.match(w.upper()) for w in words):
        tokens, err = expand_tokens(words)
        if err is not None:
            return None, err
        return {"tokens": tokens}, None

    sides: dict = {"L": [], "R": []}
    side: Optional[str] = None
    for word in words:
        m = _ARM_RE.match(word.upper())
        if m:
            side, rest = m.group(1), m.group(2)
            if rest:
                sides[side].append(rest)
            continue
        if side is None:
            return None, (
                400,
                f"'{word}' comes before any arm prefix; write e.g. 'L:MV_FWD R:STAY'",
            )
        sides[side].append(word)

    left, err = expand_tokens(sides["L"])
    if err is not None:
        return None, err
    right, err = expand_tokens(sides["R"])
    if err is not None:
        return None, err
    return {"left": left, "right": right}, None


def parse_step_request(body: dict, backend) -> tuple:
    """Normalize a /api/step body to ``(tokens, error)``.

    Accepted shapes (all case-insensitive, whitespace/comma separated; ``*N`` repeats and
    single-letter aliases are allowed everywhere):
        {"token":   "MV_FWD"}
        {"tokens":  ["MV_FWD", "MV_FWD", "GRASP"]}   or  {"tokens": "MV_FWD*2 GRASP"}
        {"command": "w*3 a g"}                      -- one raw command-box line
        {"left":    "MV_FWD", "right": "STAY"}      -- the dual-arm commit shape
    ``error`` is ``(status, message)`` or None.
    """
    if not isinstance(body, dict):
        return None, (400, "body must be a JSON object")

    if "command" in body:
        if any(k in body for k in ("token", "tokens", "left", "right")):
            return None, (400, "use either 'command' or {token|tokens|left,right}, not both")
        if not isinstance(body["command"], str):
            return None, (400, "'command' must be a string")
        parsed, err = parse_command_text(body["command"])
        if err is not None:
            return None, err
        body = parsed

    has_arm_shape = "left" in body or "right" in body
    if has_arm_shape and ("token" in body or "tokens" in body):
        return None, (400, "use either {token|tokens} or {left,right}, not both")

    if has_arm_shape:
        right, err = _as_token_list(body.get("right"))
        if err is not None:
            return None, (err[0], f"'right': {err[1]}")
        if not backend.dual_arm and any(t != STAY_TOKEN for t in right):
            return None, (
                400,
                "right arm not supported in single-arm mode: this rig has one arm, so "
                "'right' may only be omitted, null or 'STAY'. The {left,right} commit "
                "shape is reserved for the dual-arm build (collect_rollouts_web_dual.py).",
            )
        tokens, err = _as_token_list(body.get("left"))
        if err is not None:
            return None, (err[0], f"'left': {err[1]}")
    else:
        raw = body.get("tokens") if "tokens" in body else body.get("token")
        tokens, err = _as_token_list(raw)
        if err is not None:
            return None, (err[0], f"'tokens': {err[1]}")

    if not tokens:
        return None, (400, "no tokens given; expected e.g. {\"tokens\": [\"MV_FWD\", \"GRASP\"]}")

    allowed = set(backend.STEP_TOKENS) | {STAY_TOKEN}
    bad = [t for t in tokens if t not in allowed]
    if bad:
        aliases = ", ".join(f"{k}={v}" for k, v in KEY_ALIASES.items())
        return None, (
            400,
            f"illegal action token(s): {', '.join(bad)}; allowed: "
            f"{', '.join(list(backend.STEP_TOKENS) + [STAY_TOKEN])} (aliases: {aliases})",
        )
    return tokens, None
