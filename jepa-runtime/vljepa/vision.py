"""RGB frame preprocessing for V-JEPA2, matching facebook/vjepa2-vitl-fpc64-256.

Config source: ``video_preprocessor_config.json``
    size.shortest_edge = 292, center crop 256x256, rescale 1/255,
    channels_first, ImageNet mean/std.

One planning decision carries one still frame, so the frame is repeated into a
short clip; ``FRAMES`` must stay divisible by the ViT tubelet size (2).
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image

SIZE = 256
SHORTEST_EDGE = 292
FRAMES = 16
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

TRANSFORM = transforms.Compose([
    transforms.Resize(SHORTEST_EDGE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def decode_image(source):
    """Accept a path, raw PNG bytes, raw base64, or a ``data:image/...;base64,...`` URL."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(source)).convert("RGB")
    text = str(source)
    if text.startswith("data:"):
        _, _, payload = text.partition(",")
        return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    path = Path(text)
    if path.is_file():
        return Image.open(path).convert("RGB")
    try:
        return Image.open(io.BytesIO(base64.b64decode(text, validate=True))).convert("RGB")
    except Exception as error:  # noqa: BLE001
        raise ValueError(f"image is neither an existing path nor valid base64: {error}")


def preprocess_frame(source, frames: int = FRAMES):
    """Return a ``(1, frames, 3, 256, 256)`` float tensor ready for V-JEPA2."""
    if frames % 2:
        raise ValueError("frames must be divisible by the V-JEPA2 tubelet size (2)")
    image = decode_image(source)
    tensor = TRANSFORM(image)
    clip = tensor.unsqueeze(0).repeat(frames, 1, 1, 1)
    return clip.unsqueeze(0)
