"""Read simulator arrays and objects. Used by the R1 cameras."""
import numpy as np

def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    raw = np.asarray(value)
    if raw.dtype.names:
        # PhysX contact/raycast vectors use structured x/y/z float records.
        # Preserve coordinate order for scalar records and batched vectors.
        if set(raw.dtype.names) != {'x', 'y', 'z'}:
            raise ValueError('Unsupported structured native interaction vector.')
        raw = np.stack([raw[axis] for axis in ('x', 'y', 'z')], axis=-1)
    result = np.asarray(raw, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError('Interaction geometry requires finite native measurements.')
    return result

def _objects(scene):
    values = scene.objects
    return list(values.values()) if isinstance(values, dict) else list(values)
