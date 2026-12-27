import base64
import hashlib
import json
import logging
import os
import re
from typing import Any, List, Optional, Tuple

from mcp import types
from mcp.types import CallToolResult

logger = logging.getLogger(__name__)

# Characters of the spilled payload echoed back in the envelope's preview.
PREVIEW_CHARS = 512

_MIME_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "audio/wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/ogg": ".ogg",
    "application/pdf": ".pdf",
    "text/plain": ".txt",
}


def validate_result_cap_options(
    max_result_bytes: Optional[int], spill_dir: Optional[str]
) -> None:
    """Reject option combinations that cannot work together."""
    if max_result_bytes is None:
        max_result_bytes = 0
    if max_result_bytes < 0:
        raise ValueError(
            "--max-result-bytes must be 0 (disabled) or a positive integer"
        )
    if max_result_bytes > 0 and not spill_dir:
        raise ValueError(
            "--max-result-bytes requires --spill-dir to write oversized results to"
        )


def _safe_endpoint_name(endpoint_name: str) -> str:
    """Strip characters that are unsafe in a filename."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", endpoint_name) or "result"


def _binary_payload(content: Any) -> Optional[Tuple[bytes, str, str]]:
    """Return (raw_bytes, content_type, extension) for a single image/audio item."""
    if not isinstance(content, (types.ImageContent, types.AudioContent)):
        return None
    try:
        raw = base64.b64decode(content.data, validate=True)
    except Exception:
        return None
    mime_type = content.mimeType or "application/octet-stream"
    return raw, mime_type, _MIME_EXTENSIONS.get(mime_type, ".bin")


def apply_result_size_cap(
    result: CallToolResult,
    response_data: List[Any],
    endpoint_name: str,
    max_result_bytes: Optional[int],
    spill_dir: Optional[str],
) -> Optional[dict]:
    """Spill an oversized tool result to disk instead of returning it inline.

    Returns ``None`` when the cap is disabled (0/None) or the payload fits
    within ``max_result_bytes`` and the response can be returned unchanged.
    Otherwise writes the full payload to a content-addressed file under
    ``spill_dir`` and returns a small envelope describing it, so clients get
    a path to the file (plus a short preview) rather than an unbounded inline
    payload.

    A single image/audio result is spilled as its raw decoded bytes with a
    matching file extension; anything else is spilled as JSON.
    """
    if not max_result_bytes or max_result_bytes <= 0 or not spill_dir:
        return None

    contents = result.content if result else []
    binary = _binary_payload(contents[0]) if len(contents) == 1 else None

    if binary is not None:
        payload, content_type, extension = binary
        # Echo the base64 form in the preview, matching what a client would
        # have received inline.
        preview_source = contents[0].data.encode("utf-8")
    else:
        payload = json.dumps(response_data, ensure_ascii=False).encode("utf-8")
        content_type = "application/json"
        extension = ".json"
        preview_source = payload

    if len(payload) <= max_result_bytes:
        return None

    digest = hashlib.sha256(payload).hexdigest()[:12]
    filename = f"{digest}-{_safe_endpoint_name(endpoint_name)}{extension}"
    os.makedirs(spill_dir, exist_ok=True)
    path = os.path.join(spill_dir, filename)
    with open(path, "wb") as f:
        f.write(payload)

    logger.info(
        "Tool result for '%s' exceeds %d bytes; spilled %d bytes to %s",
        endpoint_name,
        max_result_bytes,
        len(payload),
        path,
    )
    return {
        "truncated": True,
        "bytes": len(payload),
        "content_type": content_type,
        "path": path,
        "preview": preview_source[:PREVIEW_CHARS].decode("utf-8", errors="replace"),
    }