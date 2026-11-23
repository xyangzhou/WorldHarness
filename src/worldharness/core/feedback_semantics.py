"""Meanings of public measurements, without task or grasp interpretation."""

# These faults require an owner-thread, measured settling check before the
# public feedback may certify that motion stopped. A stop command alone is not
# enough to certify the stop after a partial motion or timeout.
IK_REJECTION_ERRORS = frozenset(("ik_joint_jump", "arm_joint_limit"))
SETTLED_MOTION_ERRORS = frozenset(("base_motion_blocked", "arm_step_limit", "target_not_reached", "timeout")) | IK_REJECTION_ERRORS
# A completed stop/hold command returns control to the next model decision.
# Physical settling remains a separate measurement, not an episode-exit gate.
# "interrupted" is the public status of a stopped motion whose grasp was lost;
# it does not disclose privileged attachment state.
CONTINUABLE_MOTION_ERRORS = frozenset(("trunk_height_limit", "trunk_joint_limit",
    "arm_motion_blocked", "motion_stalled", "ik_nonfinite", "ik_solver_failure",
    "gripper_timeout", "interrupted")) | SETTLED_MOTION_ERRORS

FEEDBACK_SEMANTICS = {
    "command_stopped": "The action loop ended and its stop/hold command completed; no remaining macro commands will run. This does not certify physical stillness or task success.",
    "trunk_height_m": "Installed torso_link4 origin height in robot_base, computed from calibrated mechanical mounts and measured joint encoders.",
    "trunk_control_height_m": "Nominal-URDF torso height used by the trunk controller's existing workspace limits. Compare this reading with trunk_height_range_m; it can differ from calibrated trunk_height_m.",
    "requested_height_m": "Requested nominal-URDF trunk height before workspace saturation, in metres.",
    "target_height_m": "Effective nominal-URDF trunk height after workspace saturation, in metres.",
    "target_clamped": "Whether the requested trunk target was saturated at a configured workspace boundary; reaching this effective target completes the motion, not the task.",
    "signed_height_error_m": "Trunk target height minus measured control height, in metres; positive means the target is above the measured trunk.",
    "absolute_height_error_m": "Absolute trunk target height residual in metres; trunk target attainment depends only on this height residual and the configured height tolerance.",
    "completed": "The controller finished executing the command; this does not certify task success.",
    "target_reached_grasp_release": "Finger motor close/open target reached according to encoders; not object acquisition.",
    "gripper_width_m": "Measured sum of the two prismatic finger encoder positions in metres.",
    "gripper_joint_positions_m": "Individual measured finger positions; these are not contact/holding indicators.",
    "gripper_closed_open": "Encoder positions are within tolerance of the calibrated fully closed/open motor endpoints.",
    "gripper_closure_fraction": "(open_width - measured_width)/(open_width - closed_width), clipped to [0,1]; 0=open, 1=closed. Not a holding probability.",
    "gripper_open_closed_width_m": "Motor endpoint widths from the robot's finger joint limits in metres.",
    "grasp_interpretation": "The model judges grasping from measurements and images. Motor completion, full closure and nonzero width do not certify holding the requested object.",
}
