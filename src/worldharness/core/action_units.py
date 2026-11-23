"""The semantic action units — the single home of the model-facing vocabulary.

These tokens are the entire contract between the VLM and the robot: the model
emits one unit per decision, and an embodiment-specific interpreter grounds it
into motion (see ``interpreters/``). Every module that names a token imports it
from here so the vocabulary cannot drift between the prompt side, the runners,
and the interpreters.

Directional units are defined relative to the current reference view; their
metric realization (unit vectors, step sizes, rotation signs) lives in
``configs/primitives_<embodiment>.yaml``, never here.
"""

from __future__ import annotations

# Incremental end-effector translations.
MOVE_ATOMS = (
    "MV_FWD",
    "MV_BACK",
    "MV_LEFT",
    "MV_RIGHT",
    "MV_UP",
    "MV_DOWN",
)

# Mobile base only: robot-relative translations and yaw macros. Kept separate
# from MOVE_ATOMS and existing manipulation/policy vocabularies.
BASE_ATOMS = (
    "BASE_FWD",
    "BASE_BACK",
    "BASE_LEFT",
    "BASE_RIGHT",
    "BASE_TURN_LEFT",
    "BASE_TURN_RIGHT",
)

TRUNK_ATOMS = ("TRUNK_UP", "TRUNK_DOWN")

# Incremental end-effector yaw, as seen in the wrist view (optional; offered by
# the rotation plugin on embodiments that support it).
ROTATE_ATOMS = ("ROTATE_CW", "ROTATE_CCW")
# Local end-effector axes; independently enabled by capable backends.
WRIST_TILT_ATOMS = ("ROTATE_PITCH_POS", "ROTATE_PITCH_NEG",
                    "ROTATE_ROLL_POS", "ROTATE_ROLL_NEG")
WRIST_ROTATION_ATOMS = ROTATE_ATOMS + WRIST_TILT_ATOMS

# Incremental end-effector rotation about the WORLD axes through the TCP — the same frame
# the MV_* units use, so a rotation unit means the same thing whatever the hand is doing.
# PITCH/ROLL are named by where the FINGERTIPS of a downward-pointing gripper tilt, reusing
# the translation words (RT_PITCH_FWD tips them toward MV_FWD); YAW by its sense seen from
# above. Distinct from ROTATE_ATOMS, which is wrist-view yaw only. Offered by the LIBERO
# vocabulary (prompts/v5); the metric step lives in configs/primitives_<embodiment>.yaml.
RT_ATOMS = (
    "RT_ROLL_LEFT",
    "RT_ROLL_RIGHT",
    "RT_PITCH_FWD",
    "RT_PITCH_BACK",
    "RT_YAW_CW",
    "RT_YAW_CCW",
)

# Sim-controller idle token (holds the current setpoint for one env step).
STOP_ATOM = "STOP"

ATOMIC_ACTIONS = MOVE_ATOMS + ROTATE_ATOMS + (STOP_ATOM,)

# Gripper and episode-termination units.
GRASP_ATOM = "GRASP"
RELEASE_ATOM = "RELEASE"
DONE_ATOM = "DONE"
GRIPPER_ATOMS = (GRASP_ATOM, RELEASE_ATOM)
RIGHT_MOVE_ATOMS = tuple("RIGHT_" + action for action in MOVE_ATOMS)
RIGHT_ROTATE_ATOMS = tuple("RIGHT_" + action for action in ROTATE_ATOMS)
RIGHT_GRIPPER_ATOMS = tuple("RIGHT_" + action for action in GRIPPER_ATOMS)
RIGHT_WRIST_TILT_ATOMS = tuple("RIGHT_" + action for action in WRIST_TILT_ATOMS)
RIGHT_ARM_ATOMS = RIGHT_MOVE_ATOMS + RIGHT_ROTATE_ATOMS + RIGHT_WRIST_TILT_ATOMS + RIGHT_GRIPPER_ATOMS


def arm_primitive(action):
    """Map explicitly supported right-arm tokens to their shared motion kind."""
    return action[6:] if action in RIGHT_ARM_ATOMS else action


TERMINAL_ATOMS = (STOP_ATOM, DONE_ATOM)

# The fixed mobile-manipulation vocabulary. Existing optional wrist rotations
# remain separate; RT_* and STILL keep their established policy contracts.
CANONICAL_ACTIONS = BASE_ATOMS + MOVE_ATOMS + GRIPPER_ATOMS + TERMINAL_ATOMS
ROBOT_ACTIONS = BASE_ATOMS + MOVE_ATOMS + GRIPPER_ATOMS + WRIST_ROTATION_ATOMS + TRUNK_ATOMS + RIGHT_ARM_ATOMS

# Dual-arm: hold one arm stationary while the other acts. In-vocabulary for
# dual-arm policies; single-arm loops use it only as the human-override hold.
STILL_ATOM = "STILL"
