"""Compact native depth returns without losing float32 precision.

Run: python -m pytest tests/test_depth_result_format.py
"""
from copy import deepcopy
import json
import numpy as np

VERSION = 'native_float32_metadata_refs_v1'
INSTRUCTION = (
    'Depth tool results use shortest decimal numbers that recover the exact native float32 values; '
    'no depth rounding or resampling is applied. When metadata_ref is present, omitted sensor metadata '
    '(shape, dtype, unit, frame, source) is inherited from Public input definitions.depth_access.sensors[sensor], '
    'and omitted resampling/invalid_reading from Public input definitions.depth_access. '
    'Explicit result fields override inherited fields. Snapshot identity, time, coordinates, hashes and '
    'optical_z_m remain in each result; interpret optical_z_m as optical Z in metres.'
)
SENSOR_FIELDS = ('shape', 'dtype', 'unit', 'frame', 'source')
COMMON_FIELDS = ('resampling', 'invalid_reading')


def definitions_from_prompt(text):
    marker = 'Public input definitions:\n'
    if not isinstance(text, str) or marker not in text:
        return {}
    try:
        value, _ = json.JSONDecoder().raw_decode(text.split(marker, 1)[1])
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def _depth_numbers(value):
    if isinstance(value, list):
        return '[' + ','.join(_depth_numbers(v) for v in value) + ']'
    if value is None:
        return 'null'
    native = np.float32(value)
    # Only shorten an exact promoted native value. Never quantize other inputs.
    if not np.isfinite(native) or float(native) != value:
        return json.dumps(value, allow_nan=False)
    if native == 0 and np.signbit(native):
        return '-0.0'
    positional = np.format_float_positional(native, unique=True, trim='-')
    scientific = np.format_float_scientific(native, unique=True, trim='-')
    return min((positional, scientific), key=len)


def format_depth_result(result, definitions):
    """Return wire JSON and removed fields; source data is never mutated."""
    data = deepcopy(result)
    removed = []
    if data.get('ok') is True and data.get('dtype') == 'float32' and 'optical_z_m' in data:
        access = definitions.get('depth_access', {})
        sensor = access.get('sensors', {}).get(data.get('sensor')) or {}
        for fields, source in ((SENSOR_FIELDS, sensor), (COMMON_FIELDS, access)):
            for key in fields:
                if key in data and key in source and data[key] == source[key]:
                    removed.append(key)
                    del data[key]
        if removed:
            data['metadata_ref'] = 'depth_access'
        pairs = [json.dumps(k) + ':' + (_depth_numbers(v) if k == 'optical_z_m'
                 else json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
                 for k, v in data.items()]
        return '{' + ','.join(pairs) + '}', removed
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')), removed


def expand_depth_metadata(result, definitions):
    """Reconstruct factored metadata for verification or downstream consumers."""
    data = deepcopy(result)
    if data.pop('metadata_ref', None) == 'depth_access':
        access = definitions['depth_access']
        sensor = access.get('sensors', {}).get(data.get('sensor')) or {}
        for fields, source in ((SENSOR_FIELDS, sensor), (COMMON_FIELDS, access)):
            for key in fields:
                if key in source:
                    data.setdefault(key, deepcopy(source[key]))
    return data
