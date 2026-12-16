"""Client-supplied image handling: ref collection, the accept gate, and byte fetching.

Raises plain ValueError on bad input; the server layer maps it to its wire error type.
"""

from __future__ import annotations

import asyncio
import base64
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from freetoken.server.args import ServerArgs

_MAX_IMAGE_BYTES = 32 << 20
# OpenAI's detail="low": the model sees the image within a 512x512 box (aspect kept); "high" and "auto" keep the server's own cap
_LOW_DETAIL_EDGE = 512
_DETAILS = ("low", "high", "auto")


def image_ref(kind: str, data: str, detail: Any = None) -> dict[str, Any]:
    """A freetoken_ref for an image part; an unknown detail is a client error, "auto"/None leave the image alone."""
    if detail is not None and detail not in _DETAILS:
        raise ValueError(f"image detail must be one of {list(_DETAILS)}, got {detail!r}")
    ref: dict[str, Any] = {"kind": kind, "data": data}
    if detail == "low":
        ref["detail"] = "low"
    return ref


def shrink_to_low_detail(raw: bytes) -> bytes:
    """The image re-encoded as PNG within a _LOW_DETAIL_EDGE box; one already inside it is returned untouched."""
    import io

    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(raw)) as img:
        if max(img.size) <= _LOW_DETAIL_EDGE:
            return raw
        img = ImageOps.exif_transpose(img)  # the box applies to the image as shown, not as stored
        img.thumbnail((_LOW_DETAIL_EDGE, _LOW_DETAIL_EDGE), Image.Resampling.BICUBIC)
        if img.mode not in ("RGB", "RGBA", "L", "LA"):
            img = img.convert("RGBA" if "A" in img.getbands() or "transparency" in img.info else "RGB")
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()


def collect_image_refs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pop the image refs out of rendered messages in prompt order; the bare {"type": "image"} parts stay for the chat template."""
    refs: list[dict[str, Any]] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                ref = part.pop("freetoken_ref", None)
                if ref:
                    refs.append(ref)
    return refs


def image_reject_reason(config: ServerArgs) -> str | None:
    """None when this server can accept image inputs, else the client-facing reason."""
    if "image" in config.served_modalities:
        return None
    if config.mm.text_model_only:
        return "image input is disabled on this server (--text-model-only)"
    if "vision" in config.mm.disabled_encoders:
        return "image input is disabled on this server (--mm-disable)"
    return "the served model has no vision support"


def _check_media_domain(url: str, config: ServerArgs) -> None:
    """Reject a URL whose hostname is not in --allowed-media-domains; empty allowlist admits any domain."""
    from urllib.parse import urlparse

    raw = config.allowed_media_domains
    allowed = {d.strip().lower().rstrip(".") for d in raw.split(",") if d.strip()}
    if not allowed:
        return
    host = (urlparse(url).hostname or "").rstrip(".")
    if host not in allowed:
        raise ValueError(
            f"the URL must be from one of the allowed domains: {sorted(allowed)}; "
            f"input URL domain: {host or '<none>'}"
        )


def _load_local_media(url: str, config: ServerArgs) -> bytes:
    """Read a file:// ref; the resolved path must be a strict subpath of --allowed-local-media-path."""
    from pathlib import Path
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    root = config.allowed_local_media_path
    if not root:
        raise ValueError("cannot load local files without --allowed-local-media-path")
    spec = urlparse(url)
    # RFC 8089: empty authority and localhost identify the local machine.
    if spec.netloc and spec.netloc.lower().rstrip(".") != "localhost":
        raise ValueError("file:// URLs must have no host or use localhost")
    filepath = Path(url2pathname(spec.path or ""))
    # resolve() follows symlinks, so a link inside the root escaping it is rejected too
    resolved = filepath.resolve()
    if Path(root).resolve() not in resolved.parents:
        raise ValueError(
            f"the file path {filepath} must be a subpath of "
            f"--allowed-local-media-path {root}"
        )
    return resolved.read_bytes()


async def fetch_image_bytes(refs: list[dict[str, Any]], config: ServerArgs) -> list[bytes]:
    """Resolve collected image refs (URLs / base64) to raw bytes, in order."""
    out: list[bytes] = []
    for ref in refs:
        data = ref.get("data") or ""
        try:
            if ref.get("kind") == "b64":
                out.append(base64.b64decode(data))
            elif data.startswith("data:"):
                out.append(base64.b64decode(data.split(",", 1)[1]))
            elif data.startswith(("http://", "https://")):
                import httpx

                _check_media_domain(data, config)
                # redirect targets are not re-checked against the allowlist
                async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                    resp = await client.get(data)
                    resp.raise_for_status()
                    if len(resp.content) > _MAX_IMAGE_BYTES:
                        raise ValueError(f"image exceeds {_MAX_IMAGE_BYTES} bytes")
                    out.append(resp.content)
            elif data.startswith("file://"):
                out.append(_load_local_media(data, config))
            else:
                raise ValueError(
                    "unsupported image source (expect http(s)/file url or base64)"
                )
            if ref.get("detail") == "low":
                out[-1] = await asyncio.to_thread(shrink_to_low_detail, out[-1])
        except Exception as exc:  # noqa: BLE001 -- input-driven, client-classifiable
            raise ValueError(f"could not load image: {exc}") from exc
    return out


__all__ = ["collect_image_refs", "fetch_image_bytes", "image_ref", "image_reject_reason", "shrink_to_low_detail"]
