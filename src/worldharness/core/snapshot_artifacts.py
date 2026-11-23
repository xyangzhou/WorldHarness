"""Immutable encoding artifacts owned by exactly one canonical snapshot.

No global snapshot-ID cache: separate episodes may reuse numeric IDs. Files are
written from immutable bytes, never shared through writable hard links.
"""
from __future__ import annotations

import base64
import copy
import io
import json
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image


class SnapshotArtifacts:
    def __init__(self, observation, *, rgb_png=None, numeric_npy=None):
        self.observation = observation
        self.snapshot_id = observation.snapshot_id
        self.rgb = dict(rgb_png or {})
        self.numeric = dict(numeric_npy or {})
        self.transformed = {}
        self.references = {}
        self._metadata = None
        self.lock = threading.RLock()
        self.stats = {"rgb_encodes": 0, "numeric_serializations": 0, "preparation_wall_time": 0.}

    def metadata(self):
        with self.lock:
            if self._metadata is None:
                self._metadata = self.observation._metadata_uncached()
            return copy.deepcopy(self._metadata)

    def png(self, name):
        with self.lock:
            if name not in self.rgb:
                started = time.perf_counter()
                buffer = io.BytesIO()
                Image.fromarray(self.observation.rgb_images()[name]).save(buffer, format="PNG")
                self.rgb[name] = buffer.getvalue()
                self.stats["rgb_encodes"] += 1
                self.stats["preparation_wall_time"] += time.perf_counter()-started
            return self.rgb[name]

    def model_png(self, name, pixels, transform):
        if transform == "identity" and pixels is self.observation.rgb_images().get(name):
            return self.png(name)
        import hashlib
        key = (name, transform, tuple(pixels.shape), hashlib.sha256(pixels.tobytes()).hexdigest())
        with self.lock:
            if key not in self.transformed:
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, format="PNG")
                self.transformed[key] = buffer.getvalue()
                self.stats["rgb_encodes"] += 1
            return self.transformed[key]

    def npy(self, name, array):
        with self.lock:
            if name not in self.numeric:
                buffer = io.BytesIO()
                np.save(buffer, array, allow_pickle=False)
                self.numeric[name] = buffer.getvalue()
                self.stats["numeric_serializations"] += 1
            return self.numeric[name]

    def payload(self):
        metadata = self.metadata()
        for name, info in metadata["images"].items():
            if info is not None:
                info["png_base64"] = base64.b64encode(self.png(name)).decode("ascii")
        for name, info in metadata["sensors"].items():
            if info is not None:
                info["npy_base64"] = base64.b64encode(self.npy(name, getattr(self.observation.sensors, name))).decode("ascii")
        if self.observation.perception is not None:
            metadata["perception"] = self.observation.perception.to_payload()
        return metadata

    def save(self, output):
        output = Path(output).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        metadata = self.metadata()
        for name, info in metadata["images"].items():
            if info is not None:
                info["path"] = name+".png"
                (output/info["path"]).write_bytes(self.png(name))
                self.references.setdefault(name, str(output/info["path"]))
        for name, info in metadata["sensors"].items():
            if info is not None:
                info["path"] = name+".npy"
                (output/info["path"]).write_bytes(self.npy(name, getattr(self.observation.sensors, name)))
                self.references.setdefault(name, str(output/info["path"]))
        if self.observation.perception is not None:
            metadata["perception"] = self.observation.perception.save(output)
        path = output/"observation.json"
        path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        return path
