"""Human camera/recording settings, separate from Agent input visibility."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class GlobalCamera:
    name: str
    label: str
    offset_m: tuple[float, float, float]

    def __post_init__(self):
        if (not re.fullmatch(r"global_[a-z_]+", self.name) or not self.label
                or len(self.offset_m) != 3 or not all(math.isfinite(x) for x in self.offset_m)
                or sum(x*x for x in self.offset_m) < 0.01):
            raise ValueError("Global camera needs a name, label and finite nonzero offset.")
        object.__setattr__(self, "offset_m", tuple(self.offset_m))


def _global_cameras():
    return tuple(GlobalCamera(name, label, offset) for name, label, offset in (
        ("global_front", "Global · front (+X)", (0.85, 0., 1.5)),
        ("global_back", "Global · back (−X)", (-0.85, 0., 1.5)),
        ("global_left", "Global · left (+Y)", (0., 0.85, 1.5)),
        ("global_right", "Global · right (−Y)", (0., -0.85, 1.5)),
        ("global_overhead", "Global · overhead", (0., 0., 1.45)),
        ("global_diagonal", "Global · diagonal", (-0.35, -0.35, 1.35))))


@dataclass(frozen=True, slots=True)
class ViewerConfig:
    camera_size: int = 512
    focal_length: float = 12.0
    main_view: str = "head"
    global_views: tuple[GlobalCamera, ...] = field(default_factory=_global_cameras)
    depth_min_m: float = 0.1
    depth_max_m: float = 5.0
    video_size: int = 384
    video_fps: float = 30.0
    playback_speed: float = 20.0
    video_crf: int = 32
    recording_mode: str = "constant_fps"
    recording_views: tuple[str, ...] = ()
    recording_layout: str = "groups"

    def __post_init__(self):
        if (type(self.camera_size) is not int or not 64 <= self.camera_size <= 2048
                or type(self.video_size) is not int or not 64 <= self.video_size <= 2048
                or self.video_size % 2 or type(self.video_crf) is not int or not 0 <= self.video_crf <= 51):
            raise ValueError("Invalid camera/video size or H.264 CRF.")
        values = (self.depth_min_m, self.depth_max_m, self.video_fps, self.playback_speed, self.focal_length)
        if (not all(math.isfinite(x) for x in values) or not 0 <= self.depth_min_m < self.depth_max_m
                or not 1 <= self.video_fps <= 60 or not 1 <= self.playback_speed <= 60
                or not 1 <= self.focal_length <= 100):
            raise ValueError("Invalid depth range, video frame rate or playback speed.")
        cameras = tuple(self.global_views)
        if (not 4 <= len(cameras) <= 6 or any(type(x) is not GlobalCamera for x in cameras)
                or len({x.name for x in cameras}) != len(cameras)):
            raise ValueError("Configure four to six distinct global cameras.")
        if self.main_view not in {"head", "wrist", "scene", "head_depth", "wrist_depth", *(c.name for c in cameras)}:
            raise ValueError("Unknown initial human camera view.")
        object.__setattr__(self, "global_views", cameras)
        if self.recording_mode not in ("constant_fps", "snapshots", "demo"):
            raise ValueError("Unknown recording mode.")
        if self.recording_layout not in ("groups", "individual"):
            raise ValueError("Unknown recording layout.")
        if self.recording_mode == "demo" and self.recording_layout != "individual":
            raise ValueError("Demo recording requires individual camera views.")
        views = tuple("wrist" if name == "working_wrist" else name for name in self.recording_views)
        if views == ("all",):
            views = ()
        if "all" in views or len(set(views)) != len(views) or any(not re.fullmatch(r"[a-z_]+", view) for view in views):
            raise ValueError("Recording views must be distinct camera names.")
        object.__setattr__(self, "recording_views", views)

    @classmethod
    def load(cls, path: str | Path):
        values = json.loads(Path(path).read_text())
        if "global_views" in values:
            values["global_views"] = tuple(GlobalCamera(**entry) for entry in values["global_views"])
        return cls(**values)
