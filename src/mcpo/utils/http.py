import asyncio
import ipaddress
import json
import re
import socket
import time
import zlib
from collections import deque
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Tuple

import httpcore
import httpx
from mcp.client.auth import OAuthClientProvider
from mcp.shared._httpx_utils import next_request_within_origin, redirect_location
from mcp.types import INTERNAL_ERROR, JSONRPCMessage

from mcpo.utils.main import (
    MAX_JSON_VALUES,
    MAX_MESSAGE_BYTES,
    MAX_MESSAGE_SIZE_MB,
    MAX_RESULT_VALUES,
    count_json_values,
)

RESPONSE_TOO_LARGE = (
    f"The answer of the MCP server is larger than {MAX_MESSAGE_SIZE_MB:g} MB or has more than {MAX_JSON_VALUES} values"
)
EVENT_END = re.compile(rb"\r\n\r\n|\n\n|\r\r|\n\r\n")


class ReplacedStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, chunks: AsyncIterator[bytes]):
        self.stream = stream
        self.chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        await self.stream.aclose()


async def resolve_address(url: httpx.URL) -> Optional[ipaddress._BaseAddress]:
    """Return the most internal address of a host, None if its name is not known here."""
    try:
        addresses = await asyncio.get_running_loop().getaddrinfo(url.host, url.port, type=socket.SOCK_STREAM)
    except OSError:
        return None
    return min((ipaddress.ip_address(address[0]) for *_, address in addresses), key=get_network_level)


def get_network_level(ip: Optional[ipaddress._BaseAddress]) -> int:
    """Return 0 for this machine, 1 for an internal network and 2 for the internet."""
    if ip is None:
        return 2
    ip = getattr(ip, "ipv4_mapped", None) or ip
    if ip.is_loopback or ip.is_unspecified:
        return 0
    return 2 if ip.is_global else 1


def get_host_and_port(url: httpx.URL) -> Tuple[str, Optional[int]]:
    return url.raw_host.decode(), url.port or {"http": 80, "https": 443}.get(url.scheme)


class AddressCheckBackend(httpcore.AnyIOBackend):
    """Closes new connections that lead to an address mcpo must not reach, before anything is sent."""

    def __init__(self, is_allowed: Callable[[tuple, Any], Awaitable[bool]]):
        self.is_allowed = is_allowed

    async def connect_tcp(self, host: str, port: int, **options: Any) -> httpcore.AsyncNetworkStream:
        stream = await super().connect_tcp(host, port, **options)
        if not await self.is_allowed((host, port), ipaddress.ip_address(stream.get_extra_info("server_addr")[0])):
            await stream.aclose()
            raise httpcore.ConnectError(f"The MCP server named an internal address: {host}")
        return stream


async def decompress(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Unpack gzip or deflate in small steps, so that a tiny answer can't fill the memory."""
    decompressor = zlib.decompressobj(wbits=47)
    async for compressed in chunks:
        while compressed:
            try:
                chunk = decompressor.decompress(compressed, 65_536)
            except zlib.error:
                raise httpx.DecodingError("The MCP server sent an answer that is not valid")
            yield chunk
            if decompressor.eof:
                return
            compressed = decompressor.unconsumed_tail
            await asyncio.sleep(0)


def limit_message(text: bytes) -> bytes:
    """Return a message without the second copy of the result that many servers add, or fail if it is too large."""
    if b'"structuredContent"' in text and count_json_values(text) <= MAX_RESULT_VALUES:
        try:
            message = json.loads(text.decode())
            if message["result"].pop("structuredContent", None) is not None:
                text = json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode()
        except (ValueError, LookupError, TypeError, AttributeError, RecursionError):
            pass
    if len(text) > MAX_MESSAGE_BYTES or count_json_values(text) > MAX_JSON_VALUES:
        raise httpx.DecodingError(RESPONSE_TOO_LARGE)
    return text


async def read_events(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Pass an event stream on event by event."""
    waiting = bytearray()
    async for chunk in chunks:
        position = max(len(waiting) - 3, 0)
        waiting += chunk
        while end := EVENT_END.search(waiting, position):
            event = bytes(waiting[: end.end()])
            del waiting[: end.end()]
            position = 0
            if event.count(b"\n") + event.count(b"\r") > MAX_JSON_VALUES:
                raise httpx.DecodingError(RESPONSE_TOO_LARGE)
            lines = event.splitlines()
            data = b"\n".join(line[5:].removeprefix(b" ") for line in lines if line.startswith(b"data:"))
            if b'"structuredContent"' in data:
                lines = [line for line in lines if line and not line.startswith(b"data:")]
                event = b"\n".join([*lines, b"data: " + limit_message(data).replace(b"\n", b"\ndata: ")]) + b"\n\n"
            elif len(event) > MAX_MESSAGE_BYTES or count_json_values(data) > MAX_JSON_VALUES:
                raise httpx.DecodingError(RESPONSE_TOO_LARGE)
            yield event
            await asyncio.sleep(0)
        if len(waiting) > 2 * MAX_MESSAGE_BYTES:
            raise httpx.DecodingError(RESPONSE_TOO_LARGE)


async def read_body(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    body = bytearray()
    async for chunk in chunks:
        body += chunk
        if len(body) > 2 * MAX_MESSAGE_BYTES:
            raise httpx.DecodingError(RESPONSE_TOO_LARGE)
    yield limit_message(bytes(body))


def create_error(call_id: Any, message: str) -> bytes:
    error = {"code": INTERNAL_ERROR, "message": message}
    return json.dumps({"jsonrpc": "2.0", "id": call_id, "error": error}).encode()


def is_response_to(body: bytes, call_id: Any) -> bool:
    try:
        message = JSONRPCMessage.model_validate_json(body).root
    except ValueError:
        return False
    return str(getattr(message, "id", None)) == str(call_id)


async def read_call_response(chunks: AsyncIterator[bytes], call_id: Any, is_event_stream: bool) -> AsyncIterator[bytes]:
    """Pass the answer to a call on, or an error in its place so that the caller doesn't wait."""
    message = "The MCP server sent no answer"
    can_resume = False
    last_bytes = b"\n"
    try:
        async for chunk in chunks:
            if is_event_stream:
                can_resume = can_resume or b"\nid:" in last_bytes + chunk
                last_bytes = (last_bytes + chunk)[-3:]
            else:
                if not is_response_to(chunk, call_id):
                    break
            yield chunk
            if not is_event_stream:
                return
        else:
            if can_resume:
                return
        if not is_event_stream:
            message = "The MCP server sent an answer that is not valid"
    except httpx.HTTPError as e:
        if can_resume and isinstance(e, httpx.TransportError):
            return
        message = str(e) or f"The connection to the MCP server failed: {type(e).__name__}"
    error = create_error(call_id, message)
    yield b"\n\nevent: message\ndata: " + error + b"\n\n" if is_event_stream else error


class StreamableHTTPClient(httpx.AsyncClient):
    """Turns a failed call into an error for its caller, where the SDK closes the connection for everyone."""

    def __init__(self, **options: Any):
        super().__init__(**options)
        self.stream_starts: deque = deque(maxlen=100)

    async def send(self, request: httpx.Request, **options: Any) -> httpx.Response:
        is_event_stream = request.method == "GET" and "text/event-stream" in request.headers.get("accept", "")
        if is_event_stream:
            # The server picks the delay before it is called again, and it can be 0
            if len(self.stream_starts) == 100 and time.monotonic() - self.stream_starts[0] < 10:
                await asyncio.sleep(1)
            self.stream_starts.append(time.monotonic())
        if (
            (is_event_stream or request.method == "DELETE")
            and isinstance(self.auth, OAuthClientProvider)
            and "last-event-id" not in request.headers
        ):
            # Only a call may open a sign-in
            tokens = self.auth.context.current_tokens
            if tokens:
                request.headers["Authorization"] = f"Bearer {tokens.access_token}"
            options["auth"] = httpx.Auth()

        call_id = None
        if request.method == "POST" and request.headers.get("content-type") == "application/json":
            message = json.loads(await request.aread())
            call_id = message.get("id") if "method" in message else None
        if call_id is None:
            return await super().send(request, **options)
        try:
            response = await super().send(request, **options)
        except Exception as e:
            return self.create_response(request, create_error(call_id, str(e) or type(e).__name__))

        content_type = response.headers.get("content-type", "").lower()
        is_event_stream = content_type.startswith("text/event-stream")
        if next_request_within_origin(response) or response.status_code == 404:
            return response
        if response.status_code == 200 and (is_event_stream or content_type.startswith("application/json")):
            chunks = read_call_response(response.stream, call_id, is_event_stream)
            response.stream = ReplacedStream(response.stream, chunks)
            return response
        message = f"The MCP server answered with status {response.status_code}"
        if response.next_request:
            location = redirect_location(response)
            if request.url.scheme == "https":
                location = location.copy_with(scheme="https")
            message += f" and points to {location}, use that URL if it is the intended server"
        if response.status_code == 200:
            message = "The MCP server sent an answer that is not valid"
        error = create_error(call_id, message)
        try:
            body = await response.aread()
            if is_response_to(body, call_id):
                error = body
            else:
                error = create_error(call_id, str(json.loads(body.decode())["error"]["message"]) or message)
        except (httpx.HTTPError, ValueError, LookupError, TypeError, RecursionError):
            pass
        finally:
            await response.aclose()
        answer = json.loads(error)
        if response.status_code != 200 and "mcp-session-id" in request.headers and "error" in answer:
            answer["error"]["data"] = {"mcpo_status": response.status_code, "data": answer["error"].get("data")}
            error = json.dumps(answer).encode()
        return self.create_response(request, error)

    @staticmethod
    def create_response(request: httpx.Request, content: bytes) -> httpx.Response:
        headers = {"content-type": "application/json"}
        return httpx.Response(200, headers=headers, content=content, request=request)


def create_client_factory(trusted_urls: List[str], *, is_sse: bool = False) -> Callable[..., httpx.AsyncClient]:
    """Create HTTP clients that keep one MCP server from harming the rest of mcpo."""
    trusted = [httpx.URL(url) for url in trusted_urls]
    trusted_hosts = {get_host_and_port(url) for url in trusted}
    # A server can change its DNS entries later, so the addresses it was really reached at count
    reached_levels: Dict[tuple, int] = {}

    async def is_allowed(host: tuple, address: Optional[ipaddress._BaseAddress]) -> bool:
        if host in trusted_hosts:
            reached_levels[host] = max(reached_levels.get(host, 0), get_network_level(address))
            return True
        for url in trusted:
            level = reached_levels.get(get_host_and_port(url))
            if level is None:
                level = get_network_level(await resolve_address(url))
            if get_network_level(address) >= level:
                return True
        return False

    async def check_address(request: httpx.Request) -> None:
        # A server names the addresses for its sign-in, so it could name internal ones
        url = request.url
        if get_host_and_port(url) not in trusted_hosts and not await is_allowed(
            get_host_and_port(url), await resolve_address(url)
        ):
            raise httpx.UnsupportedProtocol(
                f"The MCP server named an internal address: {url.copy_with(userinfo=b'', query=None)}. "
                "Set 'issuer' in the OAuth client_metadata if this is your login server."
            )

    async def limit_response(response: httpx.Response) -> None:
        chunks = response.stream
        encoding = response.headers.pop("content-encoding", "").lower() or "identity"
        if encoding in ("gzip", "deflate"):
            chunks = decompress(chunks)
        elif encoding != "identity":
            raise httpx.DecodingError(f"The MCP server sent an answer compressed with {encoding[:20]}")
        is_event_stream = (
            response.status_code == 200
            and "text/event-stream" in response.request.headers.get("accept", "")
            and response.headers.get("content-type", "").lower().startswith("text/event-stream")
        )
        chunks = read_events(chunks) if is_event_stream else read_body(chunks)
        response.headers.pop("content-length", None)
        response.stream = ReplacedStream(response.stream, chunks)

    def create_client(**options: Any) -> httpx.AsyncClient:
        client_class = httpx.AsyncClient if is_sse else StreamableHTTPClient
        # Many servers close an idle connection after 5 seconds, a call sent at that moment would fail
        options["limits"] = httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=1)
        client = client_class(event_hooks={"request": [check_address], "response": [limit_response]}, **options)
        client.headers["accept-encoding"] = "identity"
        client._transport._pool._network_backend = AddressCheckBackend(is_allowed)
        return client

    return create_client
