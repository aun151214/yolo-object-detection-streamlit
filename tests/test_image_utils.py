from PIL import Image

from src.image_utils import pil_to_bytes


def test_pil_to_bytes_returns_bytes():
    image = Image.new("RGB", (20, 20), color="white")
    output = pil_to_bytes(image)

    assert isinstance(output, bytes)
    assert len(output) > 0
