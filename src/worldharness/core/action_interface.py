"""Fixed action contract shared by command transports and backend adapters.

This module has no simulator, robot driver, camera or model dependencies.
Backend adapters own metric steps, control loops and completion measurement.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import nullcontext
import time
from numbers import Real
import math
from typing import Any, Callable, TypedDict

from worldharness.core.action_units import BASE_ATOMS, GRIPPER_ATOMS, MOVE_ATOMS, ROTATE_ATOMS, TRUNK_ATOMS
from worldharness.core.action_units import RIGHT_MOVE_ATOMS, RIGHT_ROTATE_ATOMS, RIGHT_GRIPPER_ATOMS
from worldharness.core.action_units import WRIST_TILT_ATOMS, RIGHT_WRIST_TILT_ATOMS


@dataclass(frozen=True)
class BackendCapabilities:
    base_translation: bool = False
    base_rotation: bool = False
    ee_translation: bool = False
    gripper: bool = False
    ee_rotation: bool = False
    trunk_height: bool = False
    right_ee_translation: bool = False
    right_ee_rotation: bool = False
    right_gripper: bool = False
    ee_tilt: bool = False
    right_ee_tilt: bool = False

    def __post_init__(self):
        if any(type(value) is not bool for value in vars(self).values()):
            raise ValueError("Backend capabilities must be booleans.")

    @property
    def available_actions(self) -> tuple[str, ...]:
        """Supported robot commands, in the established presentation order.

        STOP/DONE are canonical terminal vocabulary, not newly introduced robot
        commands. Episode owners retain their existing terminal semantics.
        """
        return ((BASE_ATOMS[:4] if self.base_translation else ())
                + (BASE_ATOMS[4:] if self.base_rotation else ())
                + (MOVE_ATOMS if self.ee_translation else ())
                + (GRIPPER_ATOMS if self.gripper else ())
                + (ROTATE_ATOMS if self.ee_rotation else ())
                + (WRIST_TILT_ATOMS if self.ee_tilt else ())
                + (TRUNK_ATOMS if self.trunk_height else ())
                + (RIGHT_MOVE_ATOMS if self.right_ee_translation else ())
                + (RIGHT_ROTATE_ATOMS if self.right_ee_rotation else ())
                + (RIGHT_WRIST_TILT_ATOMS if self.right_ee_tilt else ())
                + (RIGHT_GRIPPER_ATOMS if self.right_gripper else ()))

    @property
    def action_groups(self) -> dict[str, bool]:
        """Compatibility projection for existing GUMI presentation fields."""
        groups = {"base": self.base_translation or self.base_rotation,
                  "arm": self.ee_translation or self.ee_rotation or self.ee_tilt or self.right_ee_translation or self.right_ee_rotation or self.right_ee_tilt,
                  "gripper": self.gripper or self.right_gripper}
        if self.trunk_height:
            groups["trunk"] = True
        return groups

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


class ActionResult(TypedDict):
    """JSON-compatible action outcome; backend-specific extra fields are allowed.

    success concerns this action, never overall task success. requested/actual
    are measured outcome metadata, not parameters accepted by execute().
    """
    action: str
    success: bool
    completed: bool
    timeout: bool
    requested: dict[str, Any]
    actual: dict[str, Any]
    message: str


def action_result(action: str, *, completed: bool, timeout: bool,
                  requested: dict[str, Any], actual: dict[str, Any],
                  message: str, **details: Any) -> ActionResult:
    return dict(details, action=action, success=bool(completed and not timeout
                and not details.get("cancelled", False)), completed=bool(completed),
                timeout=bool(timeout), requested=requested, actual=actual, message=message)


class ActionExecutor:
    """Canonical fixed-token boundary with an explicit aggregate macro operation.

    Inputs are single, exact, fixed tokens. GUMI may queue its existing batches,
    but calls execute() separately for each token. execute_macro() retains that
    boundary while grouping callbacks into one Agent-level command result.
    Backend exceptions propagate to the owner so fatal failures retain their
    existing stop/teardown behavior; invalid input never reaches the backend.
    """

    def __init__(self, execute_action: Callable[..., ActionResult], *,
                 capabilities: BackendCapabilities,
                 execute_metric: Callable[..., ActionResult] | None = None,
                 macro_execution: str = "primitive_replay",
                 verify_stopped: Callable[[ActionResult], None] | None = None,
                 execution_context: Callable | None = None,
                 on_result: Callable[[ActionResult], None] | None = None):
        if macro_execution not in ("primitive_replay", "metric_target"):
            raise ValueError("Unknown macro execution strategy.")
        self._execute_action = execute_action
        self._execute_metric = execute_metric
        self._verify_stopped = verify_stopped
        self.macro_execution = macro_execution
        self.capabilities = capabilities
        self.on_result = on_result
        self._execution_context = execution_context or nullcontext

    @property
    def available_actions(self) -> tuple[str, ...]:
        return self.capabilities.available_actions

    def action_allowed(self, action: object) -> bool:
        return isinstance(action, str) and action in self.available_actions

    def validate(self, action: object) -> str:
        if not self.action_allowed(action):
            raise ValueError(f"Unsupported fixed action {action!r}; available: {self.available_actions}.")
        return action

    def execute(self, action: str, *,
                should_cancel: Callable[[], bool] | None = None,
                notify_result: bool = True) -> ActionResult:
        action = self.validate(action)
        with self._execution_context():
            return self._execute(action, should_cancel=should_cancel, notify_result=notify_result)

    def _execute(self, action, *, should_cancel, notify_result):
        started = time.perf_counter()
        result = self._execute_action(action, should_cancel=should_cancel)
        if (not isinstance(result, dict) or result.get("action") != action
                or any(type(result.get(key)) is not bool for key in ("success", "completed", "timeout"))
                or not isinstance(result.get("requested"), dict)
                or not isinstance(result.get("actual"), dict)
                or not isinstance(result.get("message"), str)
                or result["success"] != bool(result["completed"] and not result["timeout"]
                                              and not result.get("cancelled", False))):
            raise RuntimeError("Backend returned an invalid ActionResult.")
        if self._verify_stopped is not None:
            self._verify_stopped(result)
        result.setdefault("timing", {})["action_control_wall_time_s"] = time.perf_counter() - started
        if notify_result and self.on_result is not None:
            self.on_result(result)
        return result

    def execute_macro(self, command, *, resolution, limits,
                      should_cancel: Callable[[], bool] | None = None,
                      on_progress: Callable[[dict], None] | None = None) -> ActionResult:
        started = time.perf_counter()
        try:
            with self._execution_context():
                return self._execute_macro(command, resolution=resolution, limits=limits,
                    should_cancel=should_cancel, on_progress=on_progress)
        finally:
            counters = getattr(self, "performance", None)
            if counters:
                counters.add("macro_wall_time", time.perf_counter()-started)

    def _execute_macro(self, command, *, resolution, limits, should_cancel=None, on_progress=None):
        """One explicit result boundary around sequential canonical executions.

        Recompile on this boundary, rather than trusting a caller-supplied plan.
        The owner retains control throughout. Native adapters defer imagery until
        the final stop; only this result advances Agent history.
        """
        from worldharness.core.action_compiler import compile_action

        plan = compile_action(command, self.capabilities, resolution, limits)
        if plan.repeat_count == 0:
            raise ValueError("DONE belongs to the episode owner; it executes no robot action.")
        if self.macro_execution == "metric_target":
            return self._execute_metric_macro(plan, limits=limits, should_cancel=should_cancel,
                                              on_progress=on_progress)
        started = time.monotonic()
        children = []
        was_cancelled = False
        exception = False

        def cancelled():
            nonlocal was_cancelled
            was_cancelled = was_cancelled or bool(should_cancel and should_cancel())
            return was_cancelled

        def progress():
            if on_progress:
                on_progress({"command": plan.command.to_dict(), "planned_count": plan.repeat_count,
                             "executed_count": len(children)})

        progress()
        for _ in range(plan.repeat_count):
            if cancelled():
                break
            try:
                child = self.execute(plan.primitive_token, should_cancel=cancelled, notify_result=False)
            except Exception:
                # Backend control loops stop in finally. Unknown stop/measurement
                # remains unknown in the aggregate; exception text stays private.
                exception = True
                break
            children.append(child)
            progress()
            cancelled()
            if not child["success"] or child.get("observable_error") or child.get("reason") in (
                    "arm_joint_limit", "ik_joint_jump", "trunk_height_limit"):
                break
        last = children[-1] if children else {}
        completed = (len(children) == plan.repeat_count and all(child["success"] for child in children)
                     and not (was_cancelled or exception))
        timeout = bool(last.get("timeout"))
        cancelled_flag = was_cancelled or (bool(last.get("cancelled")) and not timeout)
        reason = ("controller_error" if exception else "timeout" if timeout else "cancelled" if cancelled_flag
                  else "completed" if completed else last.get("reason", "controller_error"))
        actual = {}
        if children and not exception:
            # Sum only measured child deltas, never requested/compiled increments.
            # Base diagnostics are private; the observation projection substitutes
            # real odometry, if present, at the single before/after macro boundary.
            for key in ("distance_m", "delta_m", "angle_deg", "signed_angle_deg"):
                values = [child.get("actual", {}).get(key) for child in children]
                if all(isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) for value in values):
                    actual[key] = float(sum(values))
            vectors = [child.get("actual", {}).get("delta_base_m") for child in children]
            if all(isinstance(value, (list, tuple)) and len(value) == 3 for value in vectors):
                actual["delta_base_m"] = [sum(value[index] for value in vectors) for index in range(3)]
            if plan.command.action in GRIPPER_ATOMS + RIGHT_GRIPPER_ATOMS:
                actual = dict(last.get("actual", {}))
        result = action_result(plan.command.action, completed=completed, timeout=timeout,
            requested={key: value for key, value in plan.command.to_dict().items() if key != "action"},
            actual=actual, message=reason, reason=reason, cancelled=cancelled_flag,
            parameterized=True, command=plan.command.to_dict(), compilation=plan.to_dict(),
            execution={"planned_count": plan.repeat_count, "executed_count": len(children) + int(exception),
                       "remaining_count": plan.repeat_count-len(children)-int(exception),
                       "status": reason, "completed": completed},
            duration_s=time.monotonic()-started,
            control_steps=sum(child.get("control_steps", 0) for child in children),
            physics_steps_known=not exception and all("control_steps" in child for child in children),
            child_results=children)
        result["execution"].update(strategy="primitive_replay",
            equivalent_fixed_primitives=plan.repeat_count,
            actual_fixed_primitive_executions=len(children)+int(exception),
            metric_target_executions=0, controller_env_steps=result["control_steps"])
        # Reuse only final stop/recovery diagnostics; earlier stops cannot certify
        # the final command's stop. Do not claim a multi-target reach measurement.
        for key in ("stop_steps", "recovery_completed", "ik_diagnostics", "stop_stability_verified", "stop_stability", "command_stopped"):
            if key in last and not exception:
                result[key] = last[key]
        result["macro_motion_stopped"] = True if not children and not exception else None
        sink = getattr(self, "on_macro_result", None)
        if sink is not None:
            sink(result)
        if self.on_result is not None:
            self.on_result(result)
        return result

    def _execute_metric_macro(self, plan, *, limits, should_cancel, on_progress):
        """One compiled target, one guard transaction; never retry an outcome."""
        metric = plan.effective_magnitude is not None
        if metric and self._execute_metric is None:
            raise ValueError("This backend has no guarded metric execution interface.")
        started = time.monotonic()
        was_cancelled = False
        attempted = 0
        child = None
        exception = False
        def cancelled():
            nonlocal was_cancelled
            was_cancelled |= bool(should_cancel and should_cancel())
            return was_cancelled
        def progress():
            if on_progress:
                on_progress({"command": plan.command.to_dict(), "strategy": "metric_target",
                             "planned_count": 1, "executed_count": attempted,
                             "equivalent_fixed_primitives": plan.repeat_count})
        progress()
        if not cancelled():
            attempted = 1
            try:
                child = (self._execute_metric(plan.command.action, plan.effective_magnitude,
                                              should_cancel=cancelled) if metric else
                         self.execute(plan.primitive_token, should_cancel=cancelled, notify_result=False))
                # Metric adapters must return the same canonical action contract.
                if (not isinstance(child, dict) or child.get("action") != plan.command.action
                        or any(type(child.get(k)) is not bool for k in ("success", "completed", "timeout"))
                        or not isinstance(child.get("requested"), dict) or not isinstance(child.get("actual"), dict)
                        or not isinstance(child.get("message"), str)
                        or child["success"] != bool(child["completed"] and not child["timeout"]
                                                     and not child.get("cancelled", False))):
                    raise RuntimeError("Backend returned an invalid metric ActionResult.")
                if metric and self._verify_stopped is not None:
                    self._verify_stopped(child)
            except Exception:
                child, exception = None, True
            cancelled()
        progress()
        last = child or {}
        timeout = bool(last.get("timeout"))
        cancelled_flag = was_cancelled or (bool(last.get("cancelled")) and not timeout)
        completed = bool(child and child["success"] and not (timeout or cancelled_flag or exception))
        reason = ("controller_error" if exception else "timeout" if timeout else "cancelled" if cancelled_flag
                  else "completed" if completed else last.get("reason", "controller_error"))
        result = dict(last)
        # Preserve target/error/stop diagnostics from this one native controller.
        result.update(action_result(plan.command.action, completed=completed, timeout=timeout,
            requested={k: v for k, v in plan.command.to_dict().items() if k != "action"},
            actual=dict(last.get("actual", {})), message=reason, reason=reason, cancelled=cancelled_flag,
            parameterized=True, command=plan.command.to_dict(), compilation=plan.to_dict(),
            execution={"strategy": "metric_target", "planned_count": 1, "executed_count": attempted,
                       "remaining_count": 1-attempted, "status": reason, "completed": completed,
                       "equivalent_fixed_primitives": plan.repeat_count,
                       "actual_fixed_primitive_executions": attempted if not metric else 0,
                       "metric_target_executions": attempted if metric else 0,
                       "controller_env_steps": last.get("control_steps", 0)},
            duration_s=time.monotonic()-started, control_steps=last.get("control_steps", 0),
            physics_steps_known=not exception and (not attempted or "control_steps" in last),
            child_results=[child] if child else []))
        if not attempted:
            result["macro_motion_stopped"] = True
        sink = getattr(self, "on_macro_result", None)
        if sink:
            sink(result)
        if self.on_result:
            self.on_result(result)
        return result
