"""Record R1 videos with worldharness eval TASK ... --recording-mode demo."""

from contextlib import contextmanager
from pathlib import Path

from .core.viewer_config import ViewerConfig
from .sim.esi_rendering import RecordingCadence


def prepare_video(session, mode):
    """Configure only human cameras, after native reset and before the first capture."""
    if mode == "demo":
        config = ViewerConfig(camera_size=1080, video_size=1080, video_fps=5,
                              playback_speed=1, recording_mode=mode, recording_layout="individual")
    else:
        config = ViewerConfig(recording_mode=mode)
    session.configure_scene_camera()
    session.configure_human_cameras(config)
    source = session.observation_source
    source.include_scene = True
    source.human_depth_visualizations = False
    return config


def video_server_options(session, metadata, config, directory):
    metadata["scene_camera"] = True
    metadata["robot_camera_mounts"] = session.robot_camera_mounts
    metadata["performance"].update(human_recording=True, recording_hz=5.0,
                                   human_depth_visualizations=False)
    return dict(viewer_config=config, recording_dir=Path(directory))


@contextmanager
def remote_video(url):
    """Start after the scene is ready and wait for export before releasing the scene."""
    import requests

    def command(name):
        response = requests.post(f"{url}/api/{name}", json={})
        response.raise_for_status()
        result = response.json()
        if not result["ok"]:
            raise RuntimeError(result["message"])

    command("start")
    try:
        yield
    finally:
        command("stop")


@contextmanager
def local_video(session, controller, config, directory):
    """Attach to the in-process policy path for one episode."""
    from .web.teleop.esi_recording import HumanVideoRecorder

    source = session.observation_source
    recorder = HumanVideoRecorder(directory, config, metadata={"recording_hz": 5.0})
    cadence = RecordingCadence(5)
    previous_capture, previous_step = source.on_capture, controller.on_step

    def boundary(snapshot):
        if previous_capture:
            previous_capture(snapshot)
        if config.recording_mode != "demo":
            recorder.update(snapshot.human_views(), snapshot.observation.snapshot_id,
                            snapshot.observation.captured_at)

    def step():
        if previous_step:
            previous_step()
        if cadence.due(session.pipeline.og.sim.current_time, active=not recorder.model_wait_paused):
            preview = source.capture_preview(recording=True)
            recorder.update(preview.frames, f"preview_{preview.preview_id}", preview.captured_at)

    initial = source.latest_snapshot
    recorder.update(initial.human_views(), initial.observation.snapshot_id, initial.observation.captured_at)
    result = recorder.start()
    if not result["ok"]:
        raise RuntimeError(result["message"])
    source.on_capture, controller.on_step = boundary, step
    try:
        yield recorder
    finally:
        source.on_capture, controller.on_step = previous_capture, previous_step
        result = recorder.finish()
        if not result["ok"]:
            raise RuntimeError(result["message"])
