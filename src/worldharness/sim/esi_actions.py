"""Adapt the verified R1 macros to the simulator-independent action contract."""
from __future__ import annotations

from worldharness.core.action_interface import ActionExecutor, ActionResult, action_result

STOP_MESSAGES = {
    "base_motion_blocked": "Base made no sufficient progress; stopped. Inspect and choose a new direction or smaller motion.",
    "arm_joint_limit": "Arm target rejected at a joint limit; current command stopped. Inspect the new observation and choose an adjustment.",
    "ik_joint_jump": "Arm target rejected because the IK solution jumped; current command stopped. Inspect the new observation and choose an adjustment.",
    "ik_nonfinite": "Arm solution failed; stopped.",
    "ik_solver_failure": "Arm solution failed; stopped.",
    "trunk_height_limit": "Trunk height target outside the configured workspace; stopped.",
    "arm_step_limit": "Measured arm motion exceeded the configured per-step motion limit; stopped.",
    "arm_motion_blocked": "Arm motion blocked; stopped.",
    "empty_grasp": "No object held; stopped. Release and align before grasping again.",
    "grasp_lost": "Object no longer held; motion stopped.",
    "gripper_timeout": "Gripper did not settle; stopped.",
    "release_incomplete": "Release not confirmed; stopped.",
}


def r1_action_result(result: dict) -> ActionResult:
    """Add the uniform fields without dropping established diagnostic feedback.

    Each outer controller finalizes again after its hold/grasp checks, so a
    late grasp_lost cannot retain an earlier success=True.
    requested/actual contain robot feedback only; privileged debug stays in
    the existing explicitly named extra fields.
    """
    motion = result["motion"]
    if motion == "gripper":
        requested = {"state": result["requested_state"]}
        after = result["gripper_after"]
        actual = {key: after[key] for key in
                  ("gripper_width_m", "gripper_closed", "gripper_open", "holding")}
        result["holding"] = after["holding"]
    elif motion == "arm_translation":
        requested = {"delta_m": result["requested_m"], "delta_base_m": result.get("requested_delta_m")}
        actual = {"delta_m": result["actual_m"], "delta_base_m": result["actual_delta_m"]}
    elif motion == "trunk_translation":
        requested = {"delta_m": result["requested_m"], "delta_base_m": result["requested_delta_m"]}
        actual = {"delta_m": result["actual_m"], "delta_base_m": result["actual_delta_m"]}
    elif motion in ("rotation", "arm_rotation"):
        requested, actual = {"angle_deg": result["requested_deg"]}, {"angle_deg": result["actual_deg"]}
        if motion == "arm_rotation":
            requested["signed_angle_deg"] = result["signed_requested_deg"]
            actual["signed_angle_deg"] = result["signed_actual_deg"]
    elif motion == "translation":
        requested, actual = {"distance_m": result["requested_m"]}, {"distance_m": result["actual_m"]}
    else:
        raise ValueError(f"Unknown R1 result motion: {motion!r}.")
    details = {key: value for key, value in result.items() if key not in ActionResult.__annotations__}
    normalized = action_result(result["action"], completed=result["completed"], timeout=result["timeout"],
                               requested=requested, actual=actual,
                               message=STOP_MESSAGES.get(result["reason"], result["reason"]), **details)
    result.update(normalized)
    return result


def create_r1_executor(controller) -> ActionExecutor:
    """Capabilities come from the constructed controller, never a UI mode name."""
    source = getattr(controller.session, "observation_source", None)
    if source is not None:
        source.controller_state_provider = controller.controller_state
    from worldharness.sim.esi_interaction_history import public_action_begin, public_action_end, rearrangement_evidence
    controller.geometric_rearrangement_evidence = lambda: rearrangement_evidence(controller)
    from worldharness.sim.esi_visual_evidence import install_visual_evidence
    visual_evidence = install_visual_evidence(controller.session, controller)
    def synchronized_visual_evidence(observation, bindings, parameters):
        if (getattr(controller.session, "action_executing", False)
                and (not getattr(controller.session, "_action_boundary_ready", False)
                     or source is None or source.boundary_observation is not observation
                     or getattr(source, "_captured_physical_generation", None)
                     != getattr(controller.session, "_physical_step_generation", 0))):
            raise RuntimeError("Visual evidence requires a fresh synchronized action-boundary observation.")
        return visual_evidence(observation, bindings, parameters)
    controller.session.task_visual_evidence = synchronized_visual_evidence
    def guard(action):
        phase = getattr(getattr(controller.session, 'temporal_phase_controller', None), 'phase', None)
        if phase == 'phase_1':
            from worldharness.agent.survey import survey_action_allowed
            if not survey_action_allowed(action):
                raise ValueError('Phase 1 forbids object interaction.')
    def execute(action, **kwargs):
        guard(action)
        public_action_begin(controller, action)
        try:
            return controller.execute(action, **kwargs)
        finally:
            public_action_end(controller)
    def execute_metric(action, magnitude, **kwargs):
        guard(action)
        public_action_begin(controller, action)
        try:
            return controller.execute_metric(action, magnitude, **kwargs)
        finally:
            public_action_end(controller)
    executor = ActionExecutor(execute, capabilities=controller.capabilities,
                              execute_metric=execute_metric,
                              verify_stopped=controller.verify_stopped_result,
                              execution_context=getattr(controller.session, "action_execution", None),
                              on_result=source.after_action if source is not None else None)
    executor.controller_state_provider = controller.controller_state
    executor.controller = controller
    executor.performance = getattr(controller.session, "performance", None)
    from worldharness.core.action_compiler import PrimitiveResolution
    base, arm = controller.config, getattr(controller, "arm_config", None)
    rotation, trunk = getattr(controller, "rotation_config", None), getattr(controller, "trunk_controller", None)
    executor.primitive_resolution = PrimitiveResolution(
        base_translation_m=base.translation_m, base_rotation_deg=base.rotation_deg,
        arm_translation_m=arm.translation_m if arm else None,
        arm_rotation_deg=rotation.rotation_deg if rotation else None,
        trunk_translation_m=trunk.config.translation_m if trunk else None)
    return executor
