from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import httpx
import pytest
from fastapi import FastAPI
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from mcpo.main import create_dynamic_endpoints


def make_tool(name):
    return Tool(name=name, inputSchema={"type": "object"})


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True])
async def test_registers_tools_from_every_page(managed):
    app = FastAPI()
    session = AsyncMock()
    server = SimpleNamespace(serverInfo=None, instructions=None)
    session.initialize.return_value = server
    session.list_tools.side_effect = [
        ListToolsResult(tools=[make_tool("first")], nextCursor="opaque-a"),
        ListToolsResult(tools=[], nextCursor="opaque-b"),
        ListToolsResult(tools=[make_tool("last"), make_tool("hidden")]),
    ]
    session.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text="ok")]
    )
    if managed:
        async def run_operation(operation):
            return await operation

        manager = AsyncMock()
        manager.ensure_initialized.return_value = (session, server)
        manager.run_session_operation.side_effect = run_operation
        app.state.session_manager = manager
    else:
        app.state.session = session
    app.state.disabled_tools = ["hidden"]
    await create_dynamic_endpoints(app)
    paths = app.openapi()["paths"]
    assert "/first" in paths and "/last" in paths
    assert "/hidden" not in paths
    assert session.list_tools.await_args_list == [
        call(), call(cursor="opaque-a"), call(cursor="opaque-b")
    ]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/last")
    assert response.status_code == 200 and response.json() == "ok"
    session.call_tool.assert_awaited_once_with("last", arguments={})
    if managed:
        assert manager.run_session_operation.await_count == 4


@pytest.mark.asyncio
async def test_repeated_tools_cursor_does_not_register_partial_routes():
    app = FastAPI()
    session = AsyncMock()
    session.initialize.return_value = SimpleNamespace(serverInfo=None, instructions=None)
    session.list_tools.side_effect = [
        ListToolsResult(tools=[make_tool("first")], nextCursor="one"),
        ListToolsResult(tools=[], nextCursor="two"),
        ListToolsResult(tools=[], nextCursor="one"),
    ]
    app.state.session = session
    with pytest.raises(ValueError, match="repeated a cursor"):
        await create_dynamic_endpoints(app)
    assert "/first" not in app.openapi()["paths"]
