"""Exact, snapshot-bound numeric access to the Agent's native depth arrays."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from worldharness.core.sensor_observations import SENSOR_SPECS, SensorReadings, array_metadata


DEPTH_SENSORS = ("head_depth_m", "wrist_depth_m")
DEPTH_SERVER = "depth_snapshot"
DEPTH_TOOLS = ("read_depth_pixels", "read_depth_region")
MAX_QUERY_PIXELS = 256
MAX_REGION_PIXELS = 1024


def depth_functions():
    """Equivalent read-only function tools for chat-completions adapters."""
    sensor = {"type": "string", "enum": list(DEPTH_SENSORS)}
    pixel = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2}
    properties = [
        {"sensor": sensor, "pixels_uv": {"type": "array", "items": pixel,
                                        "minItems": 1, "maxItems": MAX_QUERY_PIXELS}},
        {"sensor": sensor, **{key: {"type": "integer", "minimum": 0 if key in ("u", "v") else 1}
                              for key in ("u", "v", "width", "height")}},
    ]
    descriptions = ["Read exact native float32 optical-Z depth in metres at RGB pixels [u,v], origin top-left. "
                    "Invalid readings are null; no resampling or target detection.",
                    "Read an exact native depth rectangle as a JSON matrix in metres, up to 1024 pixels. "
                    "Origin [u,v] is top-left; rows increase v, columns increase u. Invalid readings are null."]
    return [{"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": fields, "required": list(fields),
                           "additionalProperties": False}}}
            for name, description, fields in zip(DEPTH_TOOLS, descriptions, properties)]


def depth_access(observation):
    sensors = {name: info for name, info in observation.metadata()["sensors"].items()
               if name in DEPTH_SENSORS and info is not None}
    return {"available": bool(sensors), "snapshot_id": observation.snapshot_id,
            "captured_at": observation.captured_at, "sensors": sensors,
            "server": DEPTH_SERVER if sensors else None,
            "tools": list(DEPTH_TOOLS) if sensors else [],
            "coordinates": "native RGB pixel [u,v]; origin top-left, u right, v down",
            "depth_definition": "native float32 optical Z in metres; not Euclidean ray length",
            "invalid_reading": None, "resampling": "none",
            "max_pixels_per_query": MAX_QUERY_PIXELS, "max_region_pixels": MAX_REGION_PIXELS}


class DepthSnapshot:
    """No simulator, target/evaluation state, image processing, or filesystem tool."""

    def __init__(self, *, snapshot_id, captured_at, sensors):
        if set(sensors) - set(DEPTH_SENSORS):
            raise ValueError("Only head and wrist native depth are allowed.")
        self.snapshot_id, self.captured_at = snapshot_id, captured_at
        readings = SensorReadings(**sensors)
        self.arrays = {name: getattr(readings, name) for name in DEPTH_SENSORS
                       if getattr(readings, name) is not None}

    @classmethod
    def from_observation(cls, observation):
        return cls(snapshot_id=observation.snapshot_id, captured_at=observation.captured_at,
                   sensors={name: getattr(observation.sensors, name) for name in DEPTH_SENSORS})

    @classmethod
    def from_directory(cls, directory):
        root = Path(directory).resolve()
        metadata = json.loads((root / "observation.json").read_text(encoding="utf-8"))
        sensors = {}
        for name in DEPTH_SENSORS:
            info = metadata["sensors"].get(name)
            if info is None:
                continue
            if info.get("path") != name + ".npy":
                raise ValueError("Unexpected depth snapshot path.")
            path = root / info["path"]
            if path.resolve().parent != root:
                raise ValueError("Depth must belong to this observation snapshot.")
            array = np.load(path, allow_pickle=False)
            unit, frame, source = SENSOR_SPECS[name]
            expected = array_metadata(array, unit=unit, frame=frame, source=source)
            if array.dtype != np.float32 or expected != {key: value for key, value in info.items() if key not in ("path", "sha256")}:
                raise ValueError("Depth values do not match snapshot metadata.")
            sensors[name] = array
        return cls(snapshot_id=metadata["snapshot_id"], captured_at=metadata["captured_at"], sensors=sensors)

    def _array(self, sensor):
        if sensor not in self.arrays:
            raise ValueError("Requested depth sensor is unavailable in this snapshot.")
        return self.arrays[sensor]

    def _result(self, sensor):
        array = self._array(sensor)
        unit, frame, source = SENSOR_SPECS[sensor]
        return {"ok": True, "snapshot_id": self.snapshot_id, "captured_at": self.captured_at,
                "sensor": sensor, **array_metadata(array, unit=unit, frame=frame, source=source),
                "depth_definition": "optical Z", "resampling": "none", "invalid_reading": None}

    @staticmethod
    def _values(array):
        # float() preserves each float32 sensor value exactly, without clipping,
        # quantization, interpolation, colour scaling, or invented invalid ranges.
        return np.where(np.isfinite(array) & (array > 0), array, np.nan).tolist()

    @staticmethod
    def _json_values(value):
        if isinstance(value, list):
            return [DepthSnapshot._json_values(item) for item in value]
        return float(value) if np.isfinite(value) else None

    def pixels(self, sensor, pixels_uv):
        array = self._array(sensor)
        height, width = array.shape
        if not isinstance(pixels_uv, list) or not 1 <= len(pixels_uv) <= MAX_QUERY_PIXELS:
            raise ValueError(f"Request 1 to {MAX_QUERY_PIXELS} native pixels.")
        for pixel in pixels_uv:
            if (not isinstance(pixel, list) or len(pixel) != 2 or any(type(x) is not int for x in pixel)
                    or not (0 <= pixel[0] < width and 0 <= pixel[1] < height)):
                raise ValueError("Each pixel must be an in-bounds integer [u,v] in native RGB coordinates.")
        u, v = np.asarray(pixels_uv).T
        return {**self._result(sensor), "pixels_uv": pixels_uv,
                "optical_z_m": self._json_values(self._values(array[v, u]))}

    def region(self, sensor, u, v, width, height):
        array = self._array(sensor)
        if any(type(x) is not int for x in (u, v, width, height)):
            raise ValueError("Region origin and dimensions must be integers.")
        if (width < 1 or height < 1 or width * height > MAX_REGION_PIXELS or u < 0 or v < 0
                or u + width > array.shape[1] or v + height > array.shape[0]):
            raise ValueError(f"Request an in-bounds region containing 1 to {MAX_REGION_PIXELS} native pixels.")
        return {**self._result(sensor), "origin_uv": [u, v], "region_size_wh": [width, height],
                "matrix_order": "rows v, columns u",
                "optical_z_m": self._json_values(self._values(array[v:v+height, u:u+width]))}
