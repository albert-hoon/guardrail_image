from __future__ import annotations

import base64
import io

from PIL import Image

MAX_DIMENSION = 1024

ALLOWED_TYPES = {
    b"\xff\xd8\xff": "image/jpeg",
    b"\x89PNG": "image/png",
    b"GIF8": "image/gif",
    b"RIFF": "image/webp",
}


def detect_media_type(data: bytes) -> str | None:
    for magic, mime in ALLOWED_TYPES.items():
        if data[: len(magic)] == magic:
            return mime
    return None


def validate_and_resize(data: bytes, max_size_mb: int = 10) -> tuple[str, str]:
    """Validate image, resize if needed, return (base64_data, media_type).

    Raises ValueError on invalid input.
    """
    if len(data) > max_size_mb * 1024 * 1024:
        raise ValueError(f"Image exceeds {max_size_mb}MB limit")

    media_type = detect_media_type(data)
    if media_type is None:
        raise ValueError("Unsupported image format. Use JPEG, PNG, GIF, or WebP.")

    img = Image.open(io.BytesIO(data))
    w, h = img.size

    # Resize if larger than MAX_DIMENSION on any side
    if max(w, h) > MAX_DIMENSION:
        ratio = MAX_DIMENSION / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

    # Convert to JPEG for consistency (smaller payload)
    buf = io.BytesIO()
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode(), "image/jpeg"
