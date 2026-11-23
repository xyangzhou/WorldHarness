"""Allowlisted physical sensor arrays and future sensor-derived perception.

No scene/robot/evaluator object is part of the perception provider's input.
Arrays use explicit units, frames and provenance, never simulator object IDs.
"""
from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

SENSOR_SPECS = {
    "head_depth_m": ("m", "head_camera", "native_camera_depth"),
    "wrist_depth_m": ("m", "wrist_camera", "native_camera_depth"),
    "lidar_points_m": ("m", "robot_base", "native_lidar"),
    "force_torque": ("N,Nm", "robot_base", "native_force_torque"),
    "tactile": ("sensor_native", "gripper", "native_tactile"),
}
PERCEPTION_FRAMES = ("robot_base", "episode_start_base", "head_camera", "wrist_camera")


def freeze_numeric(value, *, finite=True):
    array = np.asarray(value, dtype=np.float32)
    if array.ndim not in (1, 2) or (finite and not np.isfinite(array).all()):
        raise ValueError("Sensor data must be numeric with valid dimensions.")
    return np.frombuffer(array.tobytes(), dtype=np.float32).reshape(array.shape)


def array_metadata(array, *, unit, frame, source):
    return {"shape": list(array.shape), "dtype": "float32", "unit": unit,
            "frame": frame, "source": source,
            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def encode_array(array, metadata):
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return dict(metadata, npy_base64=base64.b64encode(buffer.getvalue()).decode("ascii"))


def decode_array(payload, *, unit, frame, source):
    if (set(payload) != {"shape", "dtype", "unit", "frame", "source", "sha256", "npy_base64"}
            or payload["dtype"] != "float32" or payload["unit"] != unit
            or payload["frame"] != frame or payload["source"] != source):
        raise ValueError("Unexpected sensor provenance/metadata.")
    array = np.load(io.BytesIO(base64.b64decode(payload["npy_base64"], validate=True)), allow_pickle=False)
    if (array.dtype != np.float32 or list(array.shape) != payload["shape"]):
        raise ValueError("Sensor data does not match its snapshot metadata.")
    return array


@dataclass(frozen=True, slots=True)
class SensorReadings:
    head_depth_m: np.ndarray | None = None
    wrist_depth_m: np.ndarray | None = None
    lidar_points_m: np.ndarray | None = None
    force_torque: np.ndarray | None = None
    tactile: np.ndarray | None = None

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            depth = field.name.endswith("depth_m")
            value = freeze_numeric(value, finite=not depth)
            if ((depth and (value.ndim != 2 or 0 in value.shape or np.any(value < 0)))
                    or (field.name == "lidar_points_m" and (value.ndim != 2 or value.shape[1] != 3))
                    or (field.name == "force_torque" and value.shape != (6,))):
                raise ValueError(f"Unexpected native sensor shape/value for {field.name}: shape={value.shape}.")
            # Nonfinite depth pixels remain invalid readings; no invented range.
            object.__setattr__(self, field.name, value)

    def metadata(self):
        return {name: array_metadata(getattr(self, name), unit=spec[0], frame=spec[1], source=spec[2])
                if getattr(self, name) is not None else None for name, spec in SENSOR_SPECS.items()}

    def to_payload(self):
        return {name: encode_array(getattr(self, name), info) if info is not None else None
                for name, info in self.metadata().items()}

    @classmethod
    def from_payload(cls, payload):
        if set(payload) != set(SENSOR_SPECS):
            raise ValueError("Unreviewed sensor channels.")
        return cls(**{name: decode_array(info, unit=SENSOR_SPECS[name][0], frame=SENSOR_SPECS[name][1],
                                        source=SENSOR_SPECS[name][2]) if info is not None else None
                      for name, info in payload.items()})

    def save(self, output: Path):
        metadata = self.metadata()
        for name, info in metadata.items():
            if info is not None:
                info["path"] = f"{name}.npy"
                np.save(output / info["path"], getattr(self, name), allow_pickle=False)
        return metadata


@dataclass(frozen=True, slots=True)
class EstimatedObjectPosition:
    """A perceptual label and estimated position, never simulator registry identity."""
    label: str
    position_m: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Perception needs a nonempty visual label.")
        position = freeze_numeric(self.position_m)
        if position.shape != (3,):
            raise ValueError("Estimated position must contain three finite coordinates.")
        object.__setattr__(self, "position_m", tuple(float(x) for x in position))


@dataclass(frozen=True, slots=True)
class PerceptionEstimate:
    """Extension output computed from the given allowed snapshot; no estimator yet."""
    snapshot_id: int
    input_sensors: tuple[str, ...]
    frame: str
    objects: tuple[EstimatedObjectPosition, ...] = ()
    point_cloud_m: np.ndarray | None = None
    source: str = "estimated_from_allowed_sensors"

    def __post_init__(self):
        if (type(self.snapshot_id) is not int or self.snapshot_id < 1
                or self.frame not in PERCEPTION_FRAMES or self.source != "estimated_from_allowed_sensors"):
            raise ValueError("Perception needs an allowed frame and sensor-derived provenance.")
        inputs = tuple(self.input_sensors)
        if not inputs or not set(inputs).issubset({"agentview_rgb", "wrist_rgb", *SENSOR_SPECS}):
            raise ValueError("Perception must name its allowed input sensors.")
        objects = tuple(self.objects)
        if any(type(obj) is not EstimatedObjectPosition for obj in objects):
            raise ValueError("Perception accepts only estimated object positions.")
        object.__setattr__(self, "input_sensors", inputs)
        object.__setattr__(self, "objects", objects)
        if self.point_cloud_m is not None:
            points = freeze_numeric(self.point_cloud_m)
            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError("Estimated point cloud must be finite N x 3.")
            object.__setattr__(self, "point_cloud_m", points)

    def metadata(self):
        return {"snapshot_id": self.snapshot_id, "input_sensors": list(self.input_sensors),
                "frame": self.frame, "source": self.source,
                "objects": [{"label": obj.label, "position_m": list(obj.position_m)} for obj in self.objects],
                "point_cloud_m": array_metadata(self.point_cloud_m, unit="m", frame=self.frame, source=self.source)
                if self.point_cloud_m is not None else None}

    def to_payload(self):
        metadata = self.metadata()
        if self.point_cloud_m is not None:
            metadata["point_cloud_m"] = encode_array(self.point_cloud_m, metadata["point_cloud_m"])
        return metadata

    @classmethod
    def from_payload(cls, payload):
        if set(payload) != {"snapshot_id", "input_sensors", "frame", "source", "objects", "point_cloud_m"}:
            raise ValueError("Unreviewed perception fields.")
        points = payload["point_cloud_m"]
        return cls(snapshot_id=payload["snapshot_id"], input_sensors=payload["input_sensors"],
                   frame=payload["frame"], source=payload["source"],
                   objects=tuple(EstimatedObjectPosition(**obj) for obj in payload["objects"]),
                   point_cloud_m=decode_array(points, unit="m", frame=payload["frame"], source=payload["source"])
                   if points is not None else None)

    def save(self, output: Path):
        metadata = self.metadata()
        if self.point_cloud_m is not None:
            metadata["point_cloud_m"]["path"] = "estimated_point_cloud_m.npy"
            np.save(output / "estimated_point_cloud_m.npy", self.point_cloud_m, allow_pickle=False)
        return metadata
