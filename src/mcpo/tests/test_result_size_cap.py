import base64
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mcp import types
from mcp.types import CallToolResult

from mcpo.utils.main import get_tool_handler, process_tool_response
from mcpo.utils.result_cap import (
    apply_result_size_cap,
    validate_result_cap_options,
)


def _image_result(raw: bytes, mime: str = "image/png") -> CallToolResult:
    data = base64.b64encode(raw).decode("ascii")
    return CallToolResult(
        content=[types.ImageContent(type="image", data=data, mimeType=mime)]
    )


def _text_result(text: str) -> CallToolResult:
    return CallToolResult(content=[types.TextContent(type="text", text=text)])


def _image_response(result: CallToolResult) -> list:
    """Mimic process_tool_response for a single image content item."""
    content = result.content[0]
    return [f"data:{content.mimeType};base64,{content.data}"]


def test_cap_disabled_by_default_returns_no_envelope(tmp_path):
    result = _text_result("hello")
    response = ["hello"]
    assert apply_result_size_cap(result, response, "greet", 0, str(tmp_path)) is None
    assert apply_result_size_cap(result, response, "greet", None, None) is None


def test_small_result_passes_through(tmp_path):
    result = _text_result("hello")
    response = ["hello"]
    assert (
        apply_result_size_cap(result, response, "greet", 10_000, str(tmp_path))
        is None
    )
    assert list(tmp_path.iterdir()) == []


def test_oversized_image_is_spilled_to_disk(tmp_path):
    raw = b"\x89PNG\r\n\x1a\n" + b"x" * 5000
    result = _image_result(raw)
    response = _image_response(result)

    envelope = apply_result_size_cap(result, response, "screenshot", 1000, str(tmp_path))

    assert envelope["truncated"] is True
    assert envelope["bytes"] == len(raw)
    assert envelope["content_type"] == "image/png"
    assert envelope["preview"] == base64.b64encode(raw).decode("ascii")[:512]
    assert envelope["path"].endswith(".png")
    with open(envelope["path"], "rb") as f:
        assert f.read() == raw


def test_oversized_text_result_is_spilled_as_json(tmp_path):
    result = _text_result("y" * 5000)
    response = ["y" * 5000]

    envelope = apply_result_size_cap(result, response, "fetch", 100, str(tmp_path))

    assert envelope["truncated"] is True
    assert envelope["content_type"] == "application/json"
    assert envelope["path"].endswith(".json")
    assert envelope["preview"] == json.dumps(response, ensure_ascii=False)[:512]
    with open(envelope["path"], encoding="utf-8") as f:
        assert json.load(f) == response


def test_spill_dir_created_if_missing(tmp_path):
    target = tmp_path / "nested" / "spill"
    raw = b"a" * 5000
    result = _image_result(raw)
    response = _image_response(result)

    envelope = apply_result_size_cap(result, response, "shot", 100, str(target))

    assert target.is_dir()
    assert os.path.dirname(envelope["path"]) == str(target)


def test_spill_filename_is_content_addressed_and_sanitized(tmp_path):
    raw_a = b"a" * 5000
    raw_b = b"b" * 5000

    def spill(raw):
        result = _image_result(raw)
        response = _image_response(result)
        return apply_result_size_cap(
            result, response, "my tool/../../x", 100, str(tmp_path)
        )

    env_a = spill(raw_a)
    env_b = spill(raw_b)
    env_a_again = spill(raw_a)

    name_a = os.path.basename(env_a["path"])
    # No path traversal: the file lives directly in the spill dir.
    assert os.path.dirname(env_a["path"]) == str(tmp_path)
    # Only filesystem-safe characters remain in the name.
    assert all(c.isalnum() or c in "._-" for c in name_a)
    assert name_a.endswith(".png")
    # Content-addressed: same payload -> same name, different payload -> different name.
    assert name_a == os.path.basename(env_a_again["path"])
    assert name_a != os.path.basename(env_b["path"])


def test_mixed_content_result_is_spilled_as_json(tmp_path):
    raw = b"x" * 5000
    result = CallToolResult(
        content=[
            types.ImageContent(type="image", data=base64.b64encode(raw).decode(), mimeType="image/png"),
            types.TextContent(type="text", text="done"),
        ]
    )
    response = process_tool_response(result)

    envelope = apply_result_size_cap(result, response, "multi", 100, str(tmp_path))

    assert envelope["truncated"] is True
    assert envelope["content_type"] == "application/json"
    with open(envelope["path"], encoding="utf-8") as f:
        assert json.load(f) == response


@pytest.mark.parametrize(
    "max_bytes,spill_dir,valid",
    [
        (0, None, True),
        (None, None, True),
        (1000, "/tmp/spill", True),
        (1000, None, False),
        (-1, "/tmp/spill", False),
    ],
)
def test_validate_result_cap_options(max_bytes, spill_dir, valid):
    if valid:
        validate_result_cap_options(max_bytes, spill_dir)
    else:
        with pytest.raises(ValueError):
            validate_result_cap_options(max_bytes, spill_dir)


def _make_request(session_manager):
    async def _run_operation(operation):
        return await operation

    session_manager.run_session_operation = _run_operation
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(session_manager=session_manager))
    )


@pytest.mark.asyncio
async def test_tool_handler_returns_envelope_when_cap_exceeded(tmp_path):
    """End-to-end wiring: get_tool_handler must spill oversized results."""
    raw = b"x" * 5000
    result = CallToolResult(
        content=[
            types.ImageContent(
                type="image", data=base64.b64encode(raw).decode(), mimeType="image/png"
            )
        ],
        isError=False,
    )
    session = AsyncMock()
    session.call_tool.return_value = result
    session_manager = AsyncMock()
    session_manager.ensure_initialized.return_value = (session, None)

    tool = get_tool_handler(
        "screenshot",
        form_model_fields=None,
        result_cap_config={"max_result_bytes": 100, "spill_dir": str(tmp_path)},
    )
    response = await tool(_make_request(session_manager))

    assert response["truncated"] is True
    assert response["content_type"] == "image/png"
    assert os.path.exists(response["path"])
    with open(response["path"], "rb") as f:
        assert f.read() == raw


@pytest.mark.asyncio
async def test_tool_handler_passthrough_when_cap_disabled(tmp_path):
    """With the cap disabled the handler must return the payload unchanged."""
    result = CallToolResult(
        content=[types.TextContent(type="text", text="ok")], isError=False
    )
    session = AsyncMock()
    session.call_tool.return_value = result
    session_manager = AsyncMock()
    session_manager.ensure_initialized.return_value = (session, None)

    tool = get_tool_handler("ping", form_model_fields=None)
    response = await tool(_make_request(session_manager))

    assert response == "ok"
    assert list(tmp_path.iterdir()) == []