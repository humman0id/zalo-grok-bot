"""In-memory image downloader and resizer for multimodal vision requests.

Images stay strictly in RAM (io.BytesIO) with a hard byte cap so nothing is ever
written to disk and Colab / local VRAM stays bounded.
"""

import asyncio
import base64
import io

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

from zalo_grok.errors import TransportError

MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB download cap
MAX_IMAGE_DIM = 1024  # longest side in pixels
JPEG_QUALITY = 85


def encode_image_bytes(
    raw: bytes,
    max_dim: int = MAX_IMAGE_DIM,
    quality: int = JPEG_QUALITY,
) -> str:
    """Decode raw image bytes in memory, resize to max_dim, and return a JPEG data URL."""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            img.thumbnail((max_dim, max_dim))
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=quality, optimize=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise TransportError(f"Invalid or corrupted image: {exc}") from None

    b64 = base64.b64encode(out.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class HttpImageFetcher:
    """Downloads an image URL with a hard byte limit and converts it in memory to a JPEG data URL."""

    def __init__(
        self,
        timeout_s: float = 15.0,
        max_bytes: int = MAX_IMAGE_BYTES,
        max_dim: int = MAX_IMAGE_DIM,
    ) -> None:
        self._client = httpx.AsyncClient(timeout=timeout_s, follow_redirects=True)
        self._max_bytes = max_bytes
        self._max_dim = max_dim

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_data_url(self, url: str) -> str:
        chunks = bytearray()
        try:
            async with self._client.stream("GET", url) as res:
                if res.status_code != 200:
                    raise TransportError(f"Image download HTTP {res.status_code}")
                content_type = (res.headers.get("content-type") or "").lower()
                if content_type and not content_type.startswith("image/"):
                    raise TransportError(
                        f"Unexpected image content-type: {content_type}"
                    )
                async for chunk in res.aiter_bytes():
                    chunks.extend(chunk)
                    if len(chunks) > self._max_bytes:
                        raise TransportError(
                            f"Image exceeds {self._max_bytes // (1024 * 1024)} MB limit"
                        )
        except httpx.HTTPError as exc:
            raise TransportError(f"Failed to download image: {exc}") from None

        if not chunks:
            raise TransportError("Downloaded image was empty")
        return await asyncio.to_thread(encode_image_bytes, bytes(chunks), self._max_dim)
