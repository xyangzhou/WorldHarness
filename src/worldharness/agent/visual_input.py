"""Project model RGB inputs without changing native depth or calibration.

Used by ContextChatSession and terminal QA. Run: pytest -q tests/test_compact_input.py
"""
import base64
import io

import numpy as np
from PIL import Image


def resize_rgb(pixels, transform, max_edge):
    if max_edge is None:
        return pixels, transform
    height, width = pixels.shape[:2]
    scale = min(1., max_edge/max(height, width))
    if scale < 1.:
        size = (max(1, round(width*scale)), max(1, round(height*scale)))
        pixels = np.asarray(Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS))
        transform = f'resize_lanczos_native_{width}x{height}_to_{size[0]}x{size[1]}'
    return pixels, transform


def resize_url(url, max_edge):
    if max_edge is None or not url.startswith('data:image/'):
        return url
    _, data = url.split(',', 1)
    source = Image.open(io.BytesIO(base64.b64decode(data)))
    if max(source.size) <= max_edge:
        return url
    source.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buffer = io.BytesIO();source.save(buffer, format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()
