"""Aggregate wall-clock counters; values are inclusive and may overlap.

No step traces or file writes occur in control loops. Optional wrappers measure
the installed native API without changing its arguments or return values.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path
import threading
import time
import math
from numbers import Real


def public_action_timing(timing):
    """Allow only measured action runtime fields into transport metadata."""
    fields = ("action_control_wall_time_s", "boundary_capture_wall_time_s",
              "boundary_render_wall_time_s", "boundary_render_count",
              "unrendered_sim_step_wall_time", "controller_step_wall_time",
              "native_unrendered_control_step_count")
    if not isinstance(timing, dict):
        return {}
    return {name: timing[name] for name in fields if name in timing
            and isinstance(timing[name], Real) and not isinstance(timing[name], bool)
            and math.isfinite(timing[name]) and timing[name] >= 0}


class PerformanceCounters:
    def __init__(self):
        self.values = defaultdict(float)
        self.lock = threading.Lock()

    def add(self, name, value=1):
        with self.lock:
            self.values[name] += value

    @contextmanager
    def measure(self, name):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - started)

    def snapshot(self):
        with self.lock:
            return dict(self.values)

    def difference(self, before):
        return {key: value - before.get(key, 0) for key, value in self.snapshot().items()}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"timing_semantics": "inclusive; nested timers overlap",
                                    "metrics": self.snapshot()}, indent=2) + "\n")


def timed_method(owner, name, counters, metric, count=None):
    method = getattr(owner, name)
    @wraps(method)
    def measured(*args, **kwargs):
        started = time.perf_counter()
        try:
            return method(*args, **kwargs)
        finally:
            counters.add(metric, time.perf_counter() - started)
            if count:
                counters.add(count)
    setattr(owner, name, measured)


def instrument_native_session(session):
    """Install once after camera initialization, on the simulator owner thread."""
    if getattr(session, "_performance_instrumented", False):
        return
    session._performance_instrumented = True
    counters = session.performance
    timed_method(session.env, "step", counters, "controller_step_wall_time", "controller_env_step_count")
    timed_method(session.pipeline.og.sim, "render", counters, "render_wall_time", "explicit_render_count")
    # Native control uses an explicit adapter (and times it there); env.step
    # remains instrumented for direct non-control callers. sim.step includes
    # physics callbacks and nonphysics state updates under either render policy.
    timed_method(session.pipeline.og.sim, "step", counters, "native_sim_step_wall_time")
    sensors = {id(sensor): sensor for sensor in session.robot.sensors.values()}
    sensors.update({id(sensor): sensor for sensor in getattr(session, "global_cameras", {}).values()})
    if session.scene_camera is not None:
        sensors[id(session.scene_camera)] = session.scene_camera
    for sensor in sensors.values():
        timed_method(sensor, "get_obs", counters, "sensor_read_wall_time", "sensor_read_count")
