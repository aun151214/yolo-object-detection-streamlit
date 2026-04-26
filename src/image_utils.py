from __future__ import annotations

from io import BytesIO

from PIL import Image


def pil_to_bytes(image: Image.Image, image_format: str = "PNG") -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()
