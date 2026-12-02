"""Unmodified robot RGB inputs; numeric depth is provided separately."""
from __future__ import annotations

from worldharness.core.robot_cameras import ROBOT_CAMERA_LABELS


def reference_depth_samples(observation):
    """Native depth at robot-reference pixels; no target selection or classification."""
    import numpy as np

    samples = {}
    for name, sensor_name in (("agentview_rgb", "head_depth_m"), ("wrist_rgb", "wrist_depth_m")):
        geometry = observation.camera_geometry.get(name)
        depth = getattr(observation.sensors, sensor_name)
        reference = geometry.project(geometry.grasp_center_base_m) if geometry is not None else None
        samples[name] = None
        if reference is None or not reference["inside_image"] or depth is None:
            continue
        width, height = geometry.image_size
        if depth.shape != (height, width):
            continue
        x, y = (int(np.floor(value+.5)) for value in reference["pixel_uv"])
        if not (0 <= x < width and 0 <= y < height):
            continue
        value = float(depth[y, x])
        patch = depth[max(0, y-2):y+3, max(0, x-2):x+3]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        samples[name] = {"source": "native_camera_depth", "pixel_uv": [x, y],
            "robot_reference_optical_z_m": reference["optical_depth_m"],
            "sensor_optical_z_m": value if np.isfinite(value) and value > 0 else None,
            "patch_radius_px": 2, "patch_valid_pixels": int(len(valid)),
            "patch_median_optical_z_m": float(np.median(valid)) if len(valid) else None,
            "patch_optical_z_range_m": [float(valid.min()), float(valid.max())] if len(valid) else None}
    return samples


def image_inputs(observation, *, include_initial_overview=True):
    """Attach all initial views, then four mandatory mounted views."""
    return [(name, rgb, ('Initial global overview, frozen at episode start; not a live robot view'
                        if name == 'initial_overview_rgb' else ROBOT_CAMERA_LABELS[name]), "identity")
            for name, rgb in observation.rgb_images().items() if rgb is not None
            and (include_initial_overview or (name != 'initial_overview_rgb' and name not in OPTIONAL_RGB_CAMERAS))]


OPTIONAL_RGB_CAMERAS = (
    'chassis_front_left_rgb', 'chassis_front_right_rgb',
    'chassis_left_rgb', 'chassis_right_rgb',
)
RGB_TOOL = 'read_rgb_camera'
RGB_POLICY = (
    'RGB policy: the first turn includes the frozen initial overview and all eight mounted views. '
    'Later turns attach head, left wrist, right wrist and rear chassis RGB. '
    'The read-only sensor MCP server exposes read_rgb_camera(camera=...). Use it to inspect chassis_front_left_rgb, chassis_front_right_rgb, '
    'chassis_left_rgb or chassis_right_rgb as needed before deciding. The tool returns the exact '
    'authorized sensor snapshot, without motion or a live recapture. Historical images are not current views.'
)


def rgb_function():
    return {'type': 'function', 'function': {'name': RGB_TOOL,
        'description': 'Read one optional chassis RGB image from the current authorized sensor snapshot. No motion or recapture.',
        'parameters': {'type': 'object', 'properties': {
            'camera': {'type': 'string', 'enum': list(OPTIONAL_RGB_CAMERAS)}},
            'required': ['camera'], 'additionalProperties': False}}}


def rgb_tool_result(observation, arguments, *, logger=None, call_id=None):
    """Return public metadata and a lossless image URL from the supplied immutable snapshot."""
    import base64
    import io
    from PIL import Image

    data = {'ok': False, 'snapshot_id': observation.snapshot_id, 'captured_at': observation.captured_at}
    url = None
    if not isinstance(arguments, dict) or set(arguments) != {'camera'} or arguments['camera'] not in OPTIONAL_RGB_CAMERAS:
        data['error'] = 'Specify exactly one authorized optional camera using the camera field.'
    else:
        camera = arguments['camera']
        pixels = observation.rgb_images().get(camera)
        if pixels is None:
            data['error'] = 'The requested camera is unavailable in this authorized snapshot.'
        else:
            buffer = io.BytesIO()
            Image.fromarray(pixels).save(buffer, format='PNG')
            png = buffer.getvalue()
            data.update(ok=True, camera=camera, label=ROBOT_CAMERA_LABELS[camera],
                        shape=list(pixels.shape), transform='identity')
            url = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
    if logger:
        logger({'tool': RGB_TOOL, 'arguments': arguments, 'result': data,
                'item_id': call_id, 'source': 'model_rgb_snapshot', 'passed_to_model': True})
    return data, url


def rgb_followup(data, url, *, responses=False):
    """Supply tool-requested pixels as a portable multimodal follow-up message."""
    import json
    content = [{'type': 'input_text' if responses else 'text',
                'text': 'Requested RGB tool result: ' + json.dumps(data)}]
    if url is not None:
        content.append({'type': 'input_image', 'image_url': url} if responses else
                       {'type': 'image_url', 'image_url': {'url': url}})
    return {'role': 'user', 'content': content}


def is_rgb_followup(message):
    content = message.get('content')
    return (message.get('role') == 'user' and isinstance(content, list) and bool(content)
            and content[0].get('type') in ('text', 'input_text')
            and content[0].get('text', '').startswith('Requested RGB tool result: '))


async def rgb_mcp_result(observation, arguments, *, logger=None, call_id=None, client=None):
    """Query the sensor MCP server; HTTP adapters use an isolated per-call binding."""
    from .decision import ModelError
    if client is None:
        return rgb_tool_result(observation, arguments, logger=logger, call_id=call_id)
    result = await client.call(RGB_TOOL, arguments)
    data = result.structured_content
    if data is not None and 'png_sha256' in data:
        data = {key: value for key, value in data.items() if key != 'png_sha256'}
    if data is None:
        data = {'ok': False, 'snapshot_id': observation.snapshot_id, 'error': 'Invalid RGB tool arguments.'}
    if data.get('snapshot_id') != observation.snapshot_id or (data.get('ok') and data.get('captured_at') != observation.captured_at):
        raise ModelError('RGB MCP returned an unauthorized snapshot.')
    images = [item for item in result.content if item.type == 'image']
    if data.get('ok') and (len(images) != 1 or images[0].mime_type != 'image/png'):
        raise ModelError('RGB MCP did not return exactly one PNG image.')
    url = 'data:image/png;base64,' + images[0].data if data.get('ok') else None
    if logger:
        logger({'tool': RGB_TOOL, 'arguments': arguments, 'result': data, 'item_id': call_id,
                'source': 'model_rgb_mcp', 'passed_to_model': True})
    return data, url
