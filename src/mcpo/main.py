import asyncio
import contextlib
import json
import logging
import os
import re
import signal
import socket
import time
from collections import Counter
from contextlib import asynccontextmanager
from html import escape
from typing import Annotated, Any, AsyncIterator, Dict, List, Optional
from urllib.parse import unquote, urljoin

import uvicorn
from anyio import ClosedResourceError
from fastapi import Depends, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import JSONResponse
from pydantic import FailFast, create_model
from pydantic.json_schema import models_json_schema
from starlette.routing import Mount, Route, compile_path

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from mcp.types import (
    CallToolResult,
    ContentBlock,
    JSONRPCNotification,
    JSONRPCRequest,
    ListToolsResult,
    Tool,
)

from mcpo.utils.auth import APIKeyMiddleware, get_verify_api_key
from mcpo.utils.main import (
    MAX_REPEATED_PROPERTIES,
    MAX_SCHEMA_PROPERTIES,
    count_json_values,
    get_model_fields,
    get_tool_handler,
    normalize_server_type,
)
from mcpo.utils.config_watcher import ConfigWatcher
from mcpo.utils.http import create_client_factory
from mcpo.utils.oauth import create_oauth_provider


logger = logging.getLogger(__name__)

CONNECTION_TIMEOUT = os.getenv("CONNECTION_TIMEOUT", None)

# Seconds mcpo waits for its servers before it goes on without the slow ones
SERVER_START_TIMEOUT = 60
# Seconds until a server that never connects counts as failed, enough time for a sign-in
SERVER_CONNECT_TIMEOUT = 600
SHUTDOWN_TIMEOUT = 5
CALL_DRAIN_TIMEOUT = 30
REPLACED_CONNECTION_TIMEOUT = 300
PACKAGE_INSTALL_TIMEOUT = 30
MAX_LOG_LENGTH = 20_000
MAX_TOOL_NAME_LENGTH = 10_000


class SafeLogFormatter(logging.Formatter):
    """Keep text of an MCP server from looking like a log line of its own."""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        text = text.replace("\n", "\n    ")
        text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029]", lambda match: repr(match[0])[1:-1], text)
        if len(text) > MAX_LOG_LENGTH:
            text = f"{text[: MAX_LOG_LENGTH // 2]} [...] {text[-MAX_LOG_LENGTH // 2 :]}"
        return text


class GracefulShutdown:
    def __init__(self):
        self.shutdown_event = asyncio.Event()
        self.tasks = set()

    def handle_signal(self, sig, frame=None):
        """Handle shutdown signals gracefully"""
        logger.info(
            f"\nReceived {signal.Signals(sig).name}, initiating graceful shutdown..."
        )
        self.shutdown_event.set()

    def track_task(self, task):
        """Track tasks for cleanup"""
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)


class StrictCallToolResult(CallToolResult, title="CallToolResult"):
    content: Annotated[List[ContentBlock], FailFast()]


class StrictListToolsResult(ListToolsResult, title="ListToolsResult"):
    tools: Annotated[List[Tool], FailFast()]


# The SDK's own types collect an error for every wrong item, however many there are
STRICT_RESULT_TYPES = {
    CallToolResult: StrictCallToolResult,
    ListToolsResult: StrictListToolsResult,
}


class FilteredMessageStream:
    """Messages of an MCP server without the parts mcpo has no use for."""

    def __init__(self, stream: Any):
        self.stream = stream

    async def __aenter__(self) -> "FilteredMessageStream":
        await self.stream.__aenter__()
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.stream.__aexit__(*exc_info)

    async def __aiter__(self) -> AsyncIterator[Any]:
        async for message in self.stream:
            if not isinstance(message, Exception):
                root = message.message.root
                if isinstance(root, JSONRPCNotification):
                    continue
                if isinstance(root, JSONRPCRequest) and len(str(root.params)) > 100_000:
                    root.params = None
            yield message


class MCPClientSession(ClientSession):
    def __init__(self, read_stream: Any, write_stream: Any):
        super().__init__(FilteredMessageStream(read_stream), write_stream)

    async def send_request(self, request: Any, result_type: Any, *args: Any, **kwargs: Any) -> Any:
        result_type = STRICT_RESULT_TYPES.get(result_type, result_type)
        return await super().send_request(request, result_type, *args, **kwargs)

    async def _validate_tool_result(self, name: str, result: CallToolResult) -> None:
        """Tool results are passed on as the server sent them."""


class MCPConnectionManager:
    """
    Manages lifecycle of the MCP ClientSession and underlying transport so that
    we can reconnect transparently when the remote server drops the connection.
    """

    def __init__(
        self,
        *,
        server_type: str,
        command: Optional[str],
        args: List[str],
        env: Dict[str, str],
        cwd: Optional[str] = None,
        headers: Optional[Dict[str, str]],
        connection_timeout: Optional[int],
        auth_provider: Optional[Any] = None,
    ):
        self.server_type = normalize_server_type(server_type)
        self.command = command
        self.args = args
        self.env = env
        self.cwd = cwd
        self.headers = headers
        self.connection_timeout = connection_timeout
        self.auth_provider = auth_provider

        self._session: Optional[ClientSession] = None
        self.failed_session: Optional[ClientSession] = None
        self._connection_task = None
        self._stop_connection = None
        self._lock = asyncio.Lock()
        self._initialize_lock = asyncio.Lock()
        self._initialize_result = None
        self._initialized = False
        self._closed = False
        self.running_calls: Counter = Counter()
        self.argument_bytes = 0
        self._replaced_connections: Dict[asyncio.Task, asyncio.Event] = {}

    @property
    def current_session(self) -> Optional[ClientSession]:
        return self._session

    async def get_session(self) -> ClientSession:
        async with self._lock:
            if self._connection_task is not None and self._connection_task.done():
                await self._close_session_locked()
            if self._session is not None and self._session is self.failed_session:
                self._replace_connection()
            if self._session is None:
                await self._open_session_locked()
            return self._session

    async def ensure_initialized(self):
        session = await self.get_session()
        if self._initialized and self._initialize_result is not None:
            return session, self._initialize_result

        async with self._initialize_lock:
            if not self._initialized or self._initialize_result is None:
                initialize_result = await self.run_session_operation(session.initialize())
                self._initialize_result = initialize_result
                self._initialized = True
            else:
                initialize_result = self._initialize_result

        return session, initialize_result

    async def reconnect(self, failed_session: Optional[ClientSession]):
        async with self._lock:
            # Another caller may have reconnected already, its session must stay open
            if self._session in (None, failed_session):
                if self.server_type == "streamable-http" and self._connection_task is not None:
                    self._replace_connection()
                else:
                    await self._close_session_locked()
                await self._open_session_locked()
        # Run initialize outside of the lock to avoid deadlocks on nested calls
        return await self.ensure_initialized()

    def _replace_connection(self) -> None:
        """Close the connection once the other callers have their answers."""
        connection, stop = self._connection_task, self._stop_connection
        self._session = self._connection_task = self._stop_connection = None

        async def close_later() -> None:
            deadline = time.monotonic() + REPLACED_CONNECTION_TIMEOUT
            while self.running_calls[connection] and time.monotonic() < deadline and not stop.is_set():
                await asyncio.sleep(0.5)
            await self._stop_connection_task(connection, stop)
            del self._replaced_connections[closing]

        closing = asyncio.create_task(close_later())
        self._replaced_connections[closing] = stop

    async def close(self):
        self._closed = True
        for stop in self._replaced_connections.values():
            stop.set()
        if self._replaced_connections:
            await asyncio.wait(list(self._replaced_connections), timeout=SHUTDOWN_TIMEOUT)
        async with self._lock:
            await self._close_session_locked()

    async def _open_session_locked(self):
        if self._closed:
            raise ConnectionError("The MCP server was removed or changed")
        ready = asyncio.get_running_loop().create_future()
        self._stop_connection = asyncio.Event()
        self._connection_task = asyncio.create_task(
            self._run_connection(ready, self._stop_connection)
        )
        try:
            self._session = await asyncio.shield(ready)
        except BaseException:
            if not ready.done():
                self._connection_task.cancel()
            await self._close_session_locked()
            raise
        self._initialized = False
        self._initialize_result = None

    async def _run_connection(self, ready, stop):
        # AnyIO transport/session cancel scopes must enter and exit in one task.
        try:
            async with self._create_client_context() as connection:
                reader, writer, *_ = connection
                async with MCPClientSession(reader, writer) as session:
                    ready.set_result(session)
                    await stop.wait()
        except asyncio.CancelledError:
            if not ready.done():
                ready.cancel()
            raise
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                logger.warning("MCP connection closed with an error", exc_info=True)

    async def run_session_operation(self, operation):
        connection_task = self._connection_task
        operation_task = asyncio.create_task(operation)
        self.running_calls[connection_task] += 1
        try:
            if connection_task is None:
                raise ClosedResourceError("MCP connection is closed")
            await asyncio.wait(
                (operation_task, connection_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if operation_task.done():
                return await operation_task
            raise ConnectionError("MCP connection closed during request")
        finally:
            if not operation_task.done():
                operation_task.cancel()
            self.running_calls[connection_task] -= 1
            if not self.running_calls[connection_task]:
                del self.running_calls[connection_task]
            with contextlib.suppress(asyncio.CancelledError):
                await operation_task

    async def _close_session_locked(self):
        task, stop = self._connection_task, self._stop_connection
        self._session = None
        self._connection_task = None
        self._stop_connection = None
        self._initialized = False
        self._initialize_result = None

        if task is not None:
            await self._stop_connection_task(task, stop)

    @staticmethod
    async def _stop_connection_task(task: asyncio.Task, stop: asyncio.Event) -> None:
        stop.set()
        await asyncio.wait([task], timeout=SHUTDOWN_TIMEOUT)
        if not task.done():
            task.cancel()
            await asyncio.wait([task], timeout=SHUTDOWN_TIMEOUT)

    def _create_client_context(self):
        if self.server_type == "stdio":
            server_params = StdioServerParameters(
                command=self.command,
                args=self.args,
                env={**os.environ, **self.env},
                cwd=self.cwd,
            )
            return stdio_client(server_params)
        if self.server_type == "sse":
            timeout = self.connection_timeout or 900
            return sse_client(
                url=self.args[0],
                sse_read_timeout=timeout,
                headers=self.headers,
                httpx_client_factory=create_client_factory([self.args[0]], is_sse=True),
            )
        if self.server_type == "streamable-http":
            trusted_urls = [self.args[0]]
            if self.auth_provider:
                trusted_urls.append(self.auth_provider.context.server_url)
                if self.auth_provider.configured_issuer:
                    trusted_urls.append(self.auth_provider.configured_issuer)
            return streamablehttp_client(
                url=self.args[0],
                headers=self.headers,
                httpx_client_factory=create_client_factory(trusted_urls),
                auth=self.auth_provider,
            )
        raise ValueError(f"Unsupported server type: {self.server_type}")


def validate_server_config(server_name: str, server_cfg: Dict[str, Any]) -> None:
    """Validate individual server configuration."""
    server_type = server_cfg.get("type")

    if normalize_server_type(server_type) in ("sse", "streamable-http"):
        if not server_cfg.get("url"):
            raise ValueError(
                f"Server '{server_name}' of type '{server_type}' requires a 'url' field"
            )
    elif server_cfg.get("command"):
        # stdio server
        if not isinstance(server_cfg["command"], str):
            raise ValueError(f"Server '{server_name}' 'command' must be a string")
        if server_cfg.get("args") and not isinstance(server_cfg["args"], list):
            raise ValueError(f"Server '{server_name}' 'args' must be a list")
        if server_cfg.get("cwd") is not None and not isinstance(server_cfg["cwd"], str):
            raise ValueError(f"Server '{server_name}' 'cwd' must be a string")
    elif server_cfg.get("url") and not server_type:
        # Fallback for old SSE config without explicit type
        pass
    else:
        raise ValueError(f"Server '{server_name}' must have either 'command' for stdio or 'type' and 'url' for remote servers")
    
    # Validate disabledTools (supports camelCase & snake_case for backwards compatibility)
    disabled_tools = server_cfg.get("disabledTools")
    if disabled_tools is None:
        disabled_tools = server_cfg.get("disabled_tools")
    if disabled_tools is not None:
        if not isinstance(disabled_tools, list):
            raise ValueError(f"Server '{server_name}' 'disabledTools' must be a list")
        for tool_name in disabled_tools:
            if not isinstance(tool_name, str):
                raise ValueError(f"Server '{server_name}' 'disabledTools' must contain only strings")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load and validate config from file."""
    try:
        with open(config_path, "r", encoding="utf-8-sig") as f:
            config_data = json.load(f)

        mcp_servers = config_data.get("mcpServers", {})
        if not mcp_servers:
            logger.error(f"No 'mcpServers' found in config file: {config_path}")
            raise ValueError("No 'mcpServers' found in config file.")

        # Validate each server configuration
        for server_name, server_cfg in mcp_servers.items():
            validate_server_config(server_name, server_cfg)

        return config_data
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in config file {config_path}: {e}")
        raise
    except FileNotFoundError:
        logger.error(f"Config file not found: {config_path}")
        raise
    except ValueError as e:
        logger.error(f"Invalid configuration: {e}")
        raise


def add_docs_route(app: FastAPI) -> None:
    """Serve Swagger UI at /docs with the app title escaped."""

    async def swagger_ui_html(request: Request):
        root_path = request.scope.get("root_path", "").rstrip("/")
        return get_swagger_ui_html(
            openapi_url=root_path + app.openapi_url,
            title=escape(f"{app.title} - Swagger UI"),
        )

    app.add_route("/docs", swagger_ui_html, include_in_schema=False)


def create_sub_app(
    server_name: str,
    server_cfg: Dict[str, Any],
    cors_allow_origins,
    api_key: Optional[str],
    strict_auth: bool,
    api_dependency,
    connection_timeout,
    lifespan,
) -> FastAPI:
    """Create a sub-application for an MCP server."""
    sub_app = FastAPI(
        title=f"{server_name}",
        description=f"{server_name} MCP Server\n\n- [back to tool list](/docs)",
        version="1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    add_docs_route(sub_app)

    if api_key and strict_auth:
        sub_app.add_middleware(APIKeyMiddleware, api_key=api_key)

    sub_app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_allow_origins or ["*"],
        allow_credentials="*" not in (cors_allow_origins or ["*"]),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Configure server type and connection parameters
    if server_cfg.get("command"):
        # stdio
        sub_app.state.server_type = "stdio"
        sub_app.state.command = server_cfg["command"]
        sub_app.state.args = server_cfg.get("args", [])
        sub_app.state.env = {**os.environ, **(server_cfg.get("env") or {})}
        sub_app.state.cwd = server_cfg.get("cwd")

    server_config_type = server_cfg.get("type")
    if server_config_type == "sse" and server_cfg.get("url"):
        sub_app.state.server_type = "sse"
        sub_app.state.args = [server_cfg["url"]]
        sub_app.state.headers = server_cfg.get("headers")
    elif normalize_server_type(
        server_config_type
    ) == "streamable-http" and server_cfg.get("url"):
        url = server_cfg["url"]
        sub_app.state.server_type = "streamablehttp"
        sub_app.state.args = [url]
        sub_app.state.headers = server_cfg.get("headers")
    elif not server_config_type and server_cfg.get(
        "url"
    ):  # Fallback for old SSE config
        sub_app.state.server_type = "sse"
        sub_app.state.args = [server_cfg["url"]]
        sub_app.state.headers = server_cfg.get("headers")

    sub_app.state.cors_allow_origins = cors_allow_origins
    sub_app.state.api_dependency = api_dependency
    sub_app.state.connection_timeout = connection_timeout

    # Store list of tools to be disabled, if present (accept both key styles)
    disabled_tools = server_cfg.get("disabledTools")
    if disabled_tools is None:
        disabled_tools = server_cfg.get("disabled_tools", [])
    sub_app.state.disabled_tools = disabled_tools

    # Store OAuth configuration if present
    sub_app.state.oauth_config = server_cfg.get("oauth")

    return sub_app


def mount_config_servers(
    main_app: FastAPI,
    config_data: Dict[str, Any],
    cors_allow_origins,
    api_key: Optional[str],
    strict_auth: bool,
    api_dependency,
    connection_timeout,
    lifespan,
    path_prefix: str,
):
    """Mount MCP servers from config data."""
    mcp_servers = config_data.get("mcpServers", {})

    logger.info("Configuring MCP Servers:")
    for server_name, server_cfg in mcp_servers.items():
        sub_app = create_sub_app(
            server_name,
            server_cfg,
            cors_allow_origins,
            api_key,
            strict_auth,
            api_dependency,
            connection_timeout,
            lifespan,
        )
        mount_server(main_app, path_prefix, server_name, sub_app)


def mount_server(main_app: FastAPI, path_prefix: str, server_name: str, sub_app: FastAPI) -> None:
    """Mount an MCP server in place of its earlier version."""
    unmount_server(main_app, server_name)
    main_app.mount(f"{path_prefix}{server_name}", sub_app)
    main_app.state.servers[server_name] = sub_app
    main_app.router.routes.sort(
        key=lambda route: -len(route.path) if isinstance(route, Mount) else float("-inf")
    )


def unmount_server(main_app: FastAPI, server_name: str) -> None:
    sub_app = main_app.state.servers.pop(server_name, None)
    if sub_app is not None:
        main_app.router.routes = [
            route for route in main_app.router.routes if getattr(route, "app", None) is not sub_app
        ]


def update_server_list(main_app: FastAPI) -> None:
    """List the connected servers in the description of the main app."""
    lines = [
        f"\n    - [{name}]({urljoin(main_app.state.path_prefix, f'{name}/docs')})"
        for name, sub_app in main_app.state.servers.items()
        if getattr(sub_app.state, "is_connected", False)
    ]
    main_app.description = main_app.state.description
    if lines:
        main_app.description += "\n\n- **available tools**：" + "".join(lines)
    main_app.openapi_schema = None


async def answer_connecting(request: Request) -> JSONResponse:
    return JSONResponse({"detail": {"message": "The MCP server is still connecting"}}, status_code=503)


async def run_server(
    main_app: FastAPI,
    server_name: str,
    server_cfg: Dict[str, Any],
    sub_app: FastAPI,
    started: asyncio.Event,
    stop: asyncio.Event,
    earlier_start: Optional[asyncio.Event],
    start_delay: float,
) -> None:
    """Keep one MCP server connected until it is stopped."""
    logger.info("Initiating connection for server: %r...", server_name)
    connecting_route = Route("/{path:path}", answer_connecting, methods=["GET", "POST"])
    sub_app.router.routes.insert(0, connecting_route)
    if server_name not in main_app.state.running_servers:
        mount_server(main_app, main_app.state.path_prefix, server_name, sub_app)
    try:
        await asyncio.sleep(start_delay)
        if earlier_start:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(PACKAGE_INSTALL_TIMEOUT):
                    await earlier_start.wait()
        async with asyncio.timeout(SERVER_CONNECT_TIMEOUT) as timeout, sub_app.router.lifespan_context(sub_app):
            timeout.reschedule(None)
            sub_app.router.routes.remove(connecting_route)
            logger.info("Successfully connected to %r.", server_name)
            earlier = main_app.state.running_servers.get(server_name)
            main_app.state.running_servers[server_name] = main_app.state.starting_servers.pop(server_name)[:2]
            earlier_app = main_app.state.servers.get(server_name)
            if earlier_app is not sub_app:
                mount_server(main_app, main_app.state.path_prefix, server_name, sub_app)
            main_app.state.config_data["mcpServers"][server_name] = server_cfg
            update_server_list(main_app)
            started.set()
            if earlier:
                await stop_tasks([earlier])
            await stop.wait()
            deadline = time.monotonic() + CALL_DRAIN_TIMEOUT
            while sub_app.state.session_manager.running_calls and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
    except (Exception, asyncio.CancelledError) as e:
        is_starting = main_app.state.starting_servers.get(server_name, (None,))[0] is asyncio.current_task()
        if isinstance(e, asyncio.CancelledError) and not is_starting:
            raise
        while isinstance(e, ExceptionGroup):
            e = e.exceptions[0]
        reason = str(e) or ("no answer in time" if isinstance(e, TimeoutError) else "no details")
        action = "disconnect from" if started.is_set() else "connect to"
        logger.error("Failed to %s server %r: %s: %s", action, server_name, type(e).__name__, reason)
        if server_name in main_app.state.running_servers and not started.is_set():
            logger.warning("Server %r keeps running with its earlier config", server_name)
        if is_starting:
            del main_app.state.starting_servers[server_name]
            sub_app.router.routes.remove(connecting_route)
    finally:
        started.set()


async def start_servers(main_app: FastAPI, servers: Dict[str, tuple], timeout: float) -> None:
    """Connect MCP servers side by side. Slow ones go on connecting in the background."""
    starting = []
    package_starts = {}
    for server_name, (server_cfg, sub_app) in servers.items():
        started, stop = asyncio.Event(), asyncio.Event()
        # npx breaks a package that two servers install at the same time
        earlier_start = None
        command_line = " ".join(str(word) for word in [server_cfg.get("command"), *(server_cfg.get("args") or [])])
        package = re.search(r"\b(?:npx(?:\.cmd)?|npm exec)\s+(?:-\S+\s+)*([^-\s]\S*)", command_line)
        if package:
            earlier_start = package_starts.get(package[1])
            package_starts.setdefault(package[1], started)
        task = asyncio.create_task(
            run_server(main_app, server_name, server_cfg, sub_app, started, stop, earlier_start, 0.1 * len(starting))
        )
        main_app.state.starting_servers[server_name] = (task, stop, server_cfg)
        starting.append(started.wait())
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(timeout):
            await asyncio.gather(*starting)
    if timeout:
        for server_name in main_app.state.starting_servers:
            logger.warning("Server %r is still connecting", server_name)


async def stop_tasks(servers: List[tuple]) -> None:
    for _, stop in servers:
        stop.set()
    if servers:
        await asyncio.wait([task for task, _ in servers], timeout=3 * SHUTDOWN_TIMEOUT)


def stop_servers(main_app: FastAPI, server_names: List[str]) -> None:
    """Unmount MCP servers. They disconnect in the background after their running calls."""
    stopping = [server for server in main_app.state.stopping_servers if not server[0].done()]
    for server_name in server_names:
        if server_name in main_app.state.starting_servers:
            task, stop, _ = main_app.state.starting_servers.pop(server_name)
            task.cancel()
            stopping.append((task, stop))
        unmount_server(main_app, server_name)
        logger.info("Unmounted server: %r", server_name)
        if server_name in main_app.state.running_servers:
            stopping.append(main_app.state.running_servers.pop(server_name))
    for _, stop in stopping:
        stop.set()
    main_app.state.stopping_servers = stopping


async def reload_config_handler(main_app: FastAPI, new_config_data: Dict[str, Any]):
    """Handle config reload by comparing and updating mounted servers."""
    running_configs = main_app.state.config_data.setdefault("mcpServers", {})
    new_servers = new_config_data.get("mcpServers", {})
    starting_configs = {name: start[2] for name, start in main_app.state.starting_servers.items()}
    changed = {
        server_name: (
            server_cfg,
            create_sub_app(
                server_name,
                server_cfg,
                main_app.state.cors_allow_origins,
                main_app.state.api_key,
                main_app.state.strict_auth,
                main_app.state.api_dependency,
                main_app.state.connection_timeout,
                main_app.state.lifespan,
            ),
        )
        for server_name, server_cfg in new_servers.items()
        if server_cfg not in (running_configs.get(server_name), starting_configs.get(server_name))
    }
    known_servers = {**main_app.state.servers, **main_app.state.starting_servers}
    removed = [server_name for server_name in known_servers if server_name not in new_servers]

    logger.info("Removing servers: %s, adding or updating servers: %s", removed, list(changed))
    for server_name, server_cfg in new_servers.items():
        if server_name in starting_configs and starting_configs[server_name] != server_cfg:
            main_app.state.starting_servers.pop(server_name)[0].cancel()
    for server_name in removed:
        running_configs.pop(server_name, None)
    # A disabled tool is gone at once, even if the new version never connects
    for server_name, (_, new_app) in changed.items():
        running_app = main_app.state.servers.get(server_name)
        if running_app is not None:
            disabled_paths = {f"/{tool_name}" for tool_name in new_app.state.disabled_tools or []}
            running_app.router.routes = [
                route
                for route in running_app.router.routes
                if getattr(route, "path", None) not in disabled_paths or "POST" not in (route.methods or ())
            ]
            running_app.openapi_schema = None
            running_configs.pop(server_name, None)
    await start_servers(main_app, changed, 0)
    stop_servers(main_app, removed)
    update_server_list(main_app)
    logger.info("Config reload completed")


async def create_dynamic_endpoints(app: FastAPI, api_dependency=None):
    session_manager: Optional[MCPConnectionManager] = getattr(
        app.state, "session_manager", None
    )

    if session_manager:
        session, result = await session_manager.ensure_initialized()
        app.state.session = session
    else:
        session: Optional[ClientSession] = getattr(app.state, "session", None)
        if not session:
            raise ValueError("Session is not initialized in the app state.")
        result = await session.initialize()
    server_info = getattr(result, "serverInfo", None)
    if server_info:
        app.title = (server_info.name or app.title)[:200]
        app.description = (
            f"{server_info.name} MCP Server" if server_info.name else app.description
        )
        app.version = server_info.version or app.version

    instructions = getattr(result, "instructions", None)
    if instructions:
        app.description = instructions

    tools = []
    cursor = None
    seen_cursors = set()
    while True:
        operation = (
            session.list_tools() if cursor is None else session.list_tools(cursor=cursor)
        )
        if session_manager:
            page = await session_manager.run_session_operation(operation)
        else:
            page = await operation
        tools.extend(page.tools)
        cursor = page.nextCursor
        if cursor is None:
            break
        if cursor in seen_cursors:
            raise ValueError("MCP server repeated a cursor while listing tools")
        seen_cursors.add(cursor)
    
    # Filter out disabled tools
    disabled_tools = getattr(app.state, "disabled_tools", [])
    if disabled_tools:
        original_count = len(tools)
        tools = [tool for tool in tools if tool.name not in disabled_tools]
        filtered_count = original_count - len(tools)
        if filtered_count > 0:
            logger.info(f"Filtered out {filtered_count} tool(s) for server '{app.title}': {disabled_tools}")

    repeated_properties = 0
    endpoints = []
    for tool in tools:
        endpoint_name = tool.name
        # Some clients drop whitespace from an address and resolve its dot segments
        path = unquote(re.sub(r"[\x00-\x20]", "", endpoint_name))
        if ".." in re.split(r"[/\\?#]", path):
            logger.warning(f"Skipped tool {endpoint_name!r} for server '{app.title}': '..' is not allowed in its name")
            continue
        if len(endpoint_name) > MAX_TOOL_NAME_LENGTH:
            logger.warning("Skipped tool %r of server %r, its name is too long", endpoint_name[:200], app.title)
            continue

        await asyncio.sleep(0)
        try:
            compile_path(f"/{endpoint_name}")
        except (ValueError, AssertionError) as e:
            logger.warning("Skipped tool %r of server %r, its name is not allowed: %s", endpoint_name, app.title, e)
            continue
        models = []
        is_over_limit = repeated_properties > MAX_REPEATED_PROPERTIES
        property_counter = Counter(properties=MAX_SCHEMA_PROPERTIES if is_over_limit else 0)
        for kind, schema in (("form", tool.inputSchema), ("response", tool.outputSchema or {})):
            model_name = f"{endpoint_name}_{kind}_model"
            try:
                fields = get_model_fields(
                    model_name, schema.get("properties", {}), schema.get("required", []), schema, property_counter
                )
                models.append(create_model(model_name, **fields) if fields else None)
            except Exception as e:
                logger.warning("Skipped tool %r of server %r, its schema is broken: %s", endpoint_name, app.title, e)
                break
        if not is_over_limit:
            written_values = count_json_values(json.dumps([tool.inputSchema, tool.outputSchema]).encode())
            repeated_properties += max(property_counter["properties"] - written_values, 0)
        if len(models) == 2:
            endpoints.append((tool, *models))

    def describe_models(endpoints: List[tuple]) -> tuple:
        used_models = [(form_model, "validation") for _, form_model, _ in endpoints if form_model]
        used_models += [(response_model, "serialization") for _, _, response_model in endpoints if response_model]
        description = models_json_schema(used_models, ref_template="#/components/schemas/{model}")
        json.dumps(description[1], ensure_ascii=False, allow_nan=False).encode()
        return description

    try:
        references, definitions = describe_models(endpoints)
    except (ValueError, RecursionError):
        for endpoint in list(endpoints):
            try:
                describe_models([endpoint])
            except (ValueError, RecursionError) as e:
                logger.warning("Skipped tool %r of server %r, its schema is broken: %s", endpoint[0].name, app.title, e)
                endpoints.remove(endpoint)
        references, definitions = describe_models(endpoints)
    for tool, form_model, response_model in endpoints:
        tool_options = {}
        if form_model:
            schema = references[form_model, "validation"]
            tool_options["openapi_extra"] = {
                "requestBody": {"required": True, "content": {"application/json": {"schema": schema}}}
            }
        if response_model:
            schema = references[response_model, "serialization"]
            tool_options["responses"] = {
                200: {"content": {"application/json": {"schema": {"anyOf": [schema, {}]}}}}
            }

        app.post(
            f"/{tool.name}",
            summary=tool.name.replace("_", " ").title(),
            description=tool.description,
            dependencies=[Depends(api_dependency)] if api_dependency else [],
            **tool_options,
        )(get_tool_handler(tool.name, form_model))

    tool_schemas = jsonable_encoder(definitions.get("$defs", {}), exclude_none=True)
    create_openapi = app.openapi

    def openapi() -> Dict[str, Any]:
        spec = create_openapi()
        spec.setdefault("components", {}).setdefault("schemas", {}).update(tool_schemas)
        return spec

    app.openapi = openapi


@asynccontextmanager
async def lifespan(app: FastAPI):
    server_type = normalize_server_type(getattr(app.state, "server_type", "stdio"))
    command = getattr(app.state, "command", None)
    args = getattr(app.state, "args", [])
    args = args if isinstance(args, list) else [args]
    env = getattr(app.state, "env", {})
    cwd = getattr(app.state, "cwd", None)
    connection_timeout = getattr(app.state, "connection_timeout", CONNECTION_TIMEOUT)
    api_dependency = getattr(app.state, "api_dependency", None)

    is_main_app = not command and not (
        server_type in ["sse", "streamable-http"] and args
    )

    if is_main_app:
        servers = {
            server_name: (app.state.config_data["mcpServers"][server_name], sub_app)
            for server_name, sub_app in app.state.servers.items()
        }
        app.state.config_data = {"mcpServers": {}}
        await start_servers(app, servers, SERVER_START_TIMEOUT)
        if not app.state.running_servers and not app.state.starting_servers:
            logger.error("No MCP servers could be reached.")
        yield
        stop_servers(app, list({**app.state.servers, **app.state.starting_servers}))
        await stop_tasks(app.state.stopping_servers)
    else:
        # This is a sub-app's lifespan
        app.state.is_connected = False
        try:
            # Check for OAuth configuration
            oauth_config = getattr(app.state, "oauth_config", None)
            auth_provider = None

            if oauth_config:
                server_name = app.title
                logger.info(f"OAuth configuration detected for server: {server_name}")
                try:
                    auth_provider = await create_oauth_provider(
                        server_name=server_name,
                        mcp_url=args[0] if args else "",
                        oauth_config=oauth_config,
                        storage_type=oauth_config.get("storage_type", "file"),
                    )
                    logger.info(f"OAuth provider created for server: {server_name}")
                except Exception as e:
                    logger.error(
                        f"Failed to create OAuth provider for {server_name}: {e}"
                    )
                    raise

            if oauth_config and server_type == "stdio":
                logger.warning("OAuth not supported for stdio server type")
            if oauth_config and server_type == "sse":
                logger.warning("OAuth not supported for SSE server type")

            headers = getattr(app.state, "headers", None)
            session_manager = MCPConnectionManager(
                server_type=server_type,
                command=command,
                args=args,
                env=env,
                cwd=cwd,
                headers=headers,
                connection_timeout=connection_timeout,
                auth_provider=auth_provider,
            )
            app.state.session_manager = session_manager

            session = await session_manager.get_session()
            app.state.session = session
            await create_dynamic_endpoints(app, api_dependency=api_dependency)
            app.state.is_connected = True
            yield
        except Exception as e:
            # Log the full exception with traceback for debugging
            logger.error(
                f"Failed to connect to MCP server '{app.title}': {type(e).__name__}: {e}",
                exc_info=True,
            )
            app.state.is_connected = False
            # Re-raise the exception so it propagates to the main app's lifespan
            raise
        finally:
            session_manager = getattr(app.state, "session_manager", None)
            if session_manager:
                await session_manager.close()
                app.state.session_manager = None
            app.state.session = None


async def run(
    host: str = "127.0.0.1",
    port: int = 8000,
    api_key: Optional[str] = "",
    cors_allow_origins=["*"],
    **kwargs,
):
    # Local MCP servers get the environment, but have no use for the key
    os.environ.pop("MCPO_API_KEY", None)
    hot_reload = kwargs.get("hot_reload", False)
    # Server API Key
    api_dependency = get_verify_api_key(api_key) if api_key else None
    connection_timeout = kwargs.get("connection_timeout", None)
    strict_auth = kwargs.get("strict_auth", False)

    # MCP Server
    server_type = normalize_server_type(kwargs.get("server_type"))
    server_command = kwargs.get("server_command")

    # MCP Config
    config_path = kwargs.get("config_path")

    # mcpo server
    name = kwargs.get("name") or "MCP OpenAPI Proxy"
    description = (
        kwargs.get("description") or "Automatically generated API from MCP Tool Schemas"
    )
    version = kwargs.get("version") or "1.0"

    ssl_certfile = kwargs.get("ssl_certfile")
    ssl_keyfile = kwargs.get("ssl_keyfile")
    path_prefix = kwargs.get("path_prefix") or "/"
    root_path = kwargs.get("root_path") or ""

    # Configure logging based on LOG_LEVEL environment variable
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    try:
        numeric_level = getattr(logging, log_level, None)
        if not isinstance(numeric_level, int):
            raise ValueError(f"Invalid log level: {log_level}")
    except (ValueError, AttributeError):
        logger.warning(f"Invalid LOG_LEVEL '{log_level}', defaulting to INFO")
        numeric_level = logging.INFO

    log_handler = logging.StreamHandler()
    log_handler.setFormatter(
        SafeLogFormatter("%(asctime)s - %(levelname)s - %(message)s")
    )
    logging.basicConfig(level=numeric_level, handlers=[log_handler])

    # Suppress HTTP request logs
    class HTTPRequestFilter(logging.Filter):
        def filter(self, record):
            return not (
                record.levelname == "INFO" and "HTTP Request:" in record.getMessage()
            )

    # Apply filter to suppress HTTP request logs
    logging.getLogger("uvicorn.access").addFilter(HTTPRequestFilter())
    logging.getLogger("httpx").addFilter(HTTPRequestFilter())
    logger.info("Starting MCPO Server...")
    logger.info(f"  Name: {name}")
    logger.info(f"  Version: {version}")
    logger.info(f"  Description: {description}")
    logger.info(f"  Hostname: {socket.gethostname()}")
    logger.info(f"  Port: {port}")
    logger.info(f"  API Key: {'Provided' if api_key else 'Not Provided'}")
    logger.info(f"  CORS Allowed Origins: {cors_allow_origins}")
    if ssl_certfile:
        logger.info(f"  SSL Certificate File: {ssl_certfile}")
    if ssl_keyfile:
        logger.info(f"  SSL Key File: {ssl_keyfile}")
    logger.info(f"  Path Prefix: {path_prefix}")
    logger.info(f"  Root Path: {root_path}")

    # Create shutdown handler
    shutdown_handler = GracefulShutdown()

    main_app = FastAPI(
        title=name,
        description=description,
        version=version,
        root_path=root_path,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    add_docs_route(main_app)

    main_app.state.path_prefix = path_prefix
    main_app.state.cors_allow_origins = cors_allow_origins

    # Add middleware to protect also documentation and spec
    if api_key and strict_auth:
        main_app.add_middleware(APIKeyMiddleware, api_key=api_key)
    elif strict_auth:
        logger.warning("--strict-auth has no effect without --api-key")

    main_app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_allow_origins or ["*"],
        allow_credentials="*" not in (cors_allow_origins or ["*"]),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    headers = kwargs.get("headers")
    if headers and isinstance(headers, str):
        try:
            headers = json.loads(headers)
        except json.JSONDecodeError:
            logger.warning("Invalid JSON format for headers. Headers will be ignored.")
            headers = None

    if server_type == "sse":
        logger.info(
            f"Configuring for a single SSE MCP Server with URL {server_command[0]}"
        )
        main_app.state.server_type = "sse"
        main_app.state.args = server_command[0]  # Expects URL as the first element
        main_app.state.api_dependency = api_dependency
        main_app.state.headers = headers
    elif server_type == "streamable-http":
        logger.info(
            f"Configuring for a single StreamableHTTP MCP Server with URL {server_command[0]}"
        )
        main_app.state.server_type = "streamable-http"
        main_app.state.args = server_command[0]  # Expects URL as the first element
        main_app.state.api_dependency = api_dependency
        main_app.state.headers = headers
    elif server_command:  # This handles stdio
        logger.info(
            f"Configuring for a single Stdio MCP Server with command: {' '.join(server_command)}"
        )
        main_app.state.server_type = "stdio"  # Explicitly set type
        main_app.state.command = server_command[0]
        main_app.state.args = server_command[1:]
        main_app.state.env = os.environ.copy()
        main_app.state.api_dependency = api_dependency
    elif config_path:
        logger.info(f"Loading MCP server configurations from: {config_path}")
        config_data = load_config(config_path)
        main_app.state.servers = {}
        main_app.state.starting_servers = {}
        main_app.state.running_servers = {}
        main_app.state.stopping_servers = []
        main_app.state.description = description
        mount_config_servers(
            main_app,
            config_data,
            cors_allow_origins,
            api_key,
            strict_auth,
            api_dependency,
            connection_timeout,
            lifespan,
            path_prefix,
        )

        # Store config info and app state for hot reload
        main_app.state.config_path = config_path
        main_app.state.config_data = config_data
        main_app.state.api_key = api_key
        main_app.state.strict_auth = strict_auth
        main_app.state.api_dependency = api_dependency
        main_app.state.connection_timeout = connection_timeout
        main_app.state.lifespan = lifespan
    else:
        logger.error("MCPO server_command or config_path must be provided.")
        raise ValueError("You must provide either server_command or config.")

    # Setup hot reload if enabled and config_path is provided
    config_watcher = None
    if hot_reload and config_path:
        logger.info(f"Enabling hot reload for config file: {config_path}")

        reload_lock = asyncio.Lock()

        async def reload_callback(new_config):
            async with reload_lock:
                await reload_config_handler(main_app, load_config(config_path))

        config_watcher = ConfigWatcher(config_path, reload_callback)
        config_watcher.start()

    logger.info("Uvicorn server starting...")
    uvicorn_log_level = log_level.lower()

    config = uvicorn.Config(
        app=main_app,
        host=host,
        port=port,
        ssl_certfile=ssl_certfile,
        ssl_keyfile=ssl_keyfile,
        log_level=uvicorn_log_level,
        timeout_graceful_shutdown=CALL_DRAIN_TIMEOUT,
    )
    server = uvicorn.Server(config)

    # Setup signal handlers
    try:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(
                sig, lambda s=sig: shutdown_handler.handle_signal(s)
            )
    except NotImplementedError:
        logger.warning(
            "loop.add_signal_handler is not available on this platform. Using signal.signal()."
        )
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda s, f: shutdown_handler.handle_signal(s))

    # Modified server startup
    try:
        # Create server task
        server_task = asyncio.create_task(server.serve())
        shutdown_handler.track_task(server_task)

        # Wait for either the server to fail or a shutdown signal
        shutdown_wait_task = asyncio.create_task(shutdown_handler.shutdown_event.wait())
        done, pending = await asyncio.wait(
            [server_task, shutdown_wait_task],
            return_when=asyncio.FIRST_COMPLETED,
        )

        if server_task in done:
            # Check if the server task raised an exception
            try:
                server_task.result()  # This will raise the exception if there was one
                logger.warning("Server task exited unexpectedly. Initiating shutdown.")
            except SystemExit as e:
                logger.error(f"Server failed to start: {e}")
                raise  # Re-raise SystemExit to maintain proper exit behavior
            except Exception as e:
                logger.error(f"Server task failed with exception: {e}")
                raise
            shutdown_handler.shutdown_event.set()

        # Cancel the other task
        if shutdown_wait_task in pending:
            shutdown_wait_task.cancel()
            try:
                await shutdown_wait_task
            except asyncio.CancelledError:
                pass

        # Graceful shutdown if server didn't fail with SystemExit
        logger.info("Initiating server shutdown...")
        server.should_exit = True

        # Cancel all tracked tasks
        if not server.started:
            for task in list(shutdown_handler.tasks):
                if not task.done():
                    task.cancel()

        # Wait for all tasks to complete
        if shutdown_handler.tasks:
            await asyncio.gather(*shutdown_handler.tasks, return_exceptions=True)

    except SystemExit:
        # Re-raise SystemExit to allow proper program termination
        logger.info("Server startup failed, exiting...")
        raise
    except Exception as e:
        logger.error(f"Error during server execution: {e}")
        raise
    finally:
        # Stop config watcher if it was started
        if config_watcher:
            config_watcher.stop()
        logger.info("Server shutdown complete")
