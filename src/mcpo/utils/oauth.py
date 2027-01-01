import asyncio
import json
import logging
import os
import hashlib
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
import webbrowser
import threading
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from mcp.client.auth import OAuthClientProvider, OAuthFlowError, TokenStorage
from mcp.client.auth.utils import issuers_match
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
from pydantic import AnyUrl

logger = logging.getLogger(__name__)

def _load_callback_html(status: str, title: str, heading: str, message: str, action_text: str) -> str:
    """Load and render the OAuth callback HTML template"""
    template_path = Path(__file__).parent / "oauth_callback.html"
    
    try:
        logger.debug(f"Loading OAuth template from: {template_path}")
        logger.debug(f"Template exists: {template_path.exists()}")
        
        with open(template_path, 'r', encoding='utf-8') as f:
            template = f.read()
        
        logger.debug(f"Template loaded, length: {len(template)}")
        
        # Define icons and status classes
        icon = "✓" if status == "success" else "✕"
        status_class = status
        
        # Replace template variables
        html = template.format(
            title=title,
            status_class=status_class,
            icon=icon,
            heading=heading,
            message=message,
            action_text=action_text
        )
        
        logger.debug("Template rendered successfully")
        return html
    except Exception as e:
        logger.error(f"Failed to load OAuth callback template from {template_path}: {e}")
        logger.error(f"Template path exists: {template_path.exists()}")
        # Fallback to simple HTML
        return f"<html><body><h2>{heading}</h2><p>{message}</p></body></html>"

class InMemoryTokenStorage(TokenStorage):
    """Simple in-memory token storage per server instance"""
    def __init__(self, server_name: str):
        self.server_name = server_name
        self.tokens: Optional[OAuthToken] = None
        self.client_info: Optional[OAuthClientInformationFull] = None
        
    async def get_tokens(self) -> Optional[OAuthToken]:
        return self.tokens
        
    async def set_tokens(self, tokens: OAuthToken) -> None:
        self.tokens = tokens
        logger.info(f"OAuth tokens stored for server: {self.server_name}")
        
    async def get_client_info(self) -> Optional[OAuthClientInformationFull]:
        return self.client_info
        
    async def set_client_info(self, info: OAuthClientInformationFull) -> None:
        self.client_info = info


class FileTokenStorage(TokenStorage):
    """File-based token storage with per-server isolation"""
    def __init__(self, server_name: str, addresses: List[str], storage_dir: str = None):
        self.server_name = server_name
        # A server with a new address must not get the sign-in of the old one
        identity = json.dumps([server_name, *addresses])
        safe_name = hashlib.sha256(identity.encode()).hexdigest()
        if storage_dir is None:
            storage_dir = os.path.expanduser("~/.mcpo/tokens")
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.chmod(0o700)
        self.token_file = self.storage_dir / f"{safe_name}_tokens.json"
        self.client_file = self.storage_dir / f"{safe_name}_client.json"
        # Files of 0.0.25 and older don't tell whose sign-in they hold
        old_name = hashlib.md5(server_name.encode()).hexdigest()[:8]
        for old_file in self.storage_dir.glob(f"{old_name}_*.json"):
            old_file.unlink(missing_ok=True)
        
    async def get_tokens(self) -> Optional[OAuthToken]:
        if self.token_file.exists():
            try:
                with open(self.token_file, 'r') as f:
                    data = json.load(f)
                    return OAuthToken.model_validate(data)
            except Exception as e:
                logger.error(f"Failed to load tokens for {self.server_name}: {e}")
        return None
        
    async def set_tokens(self, tokens: OAuthToken) -> None:
        try:
            with open(self.token_file, 'w') as f:
                json.dump(tokens.model_dump(mode='json'), f)
            logger.info(f"OAuth tokens persisted for server: {self.server_name}")
        except Exception as e:
            logger.error(f"Failed to save tokens for {self.server_name}: {e}")
            
    async def get_client_info(self) -> Optional[OAuthClientInformationFull]:
        if self.client_file.exists():
            try:
                with open(self.client_file, 'r') as f:
                    data = json.load(f)
                    return OAuthClientInformationFull.model_validate(data)
            except Exception as e:
                logger.error(f"Failed to load client info for {self.server_name}: {e}")
        return None
        
    async def set_client_info(self, info: OAuthClientInformationFull) -> None:
        try:
            with open(self.client_file, 'w') as f:
                json.dump(info.model_dump(mode='json'), f)
        except Exception as e:
            logger.error(f"Failed to save client info for {self.server_name}: {e}")


class CallbackHandler(BaseHTTPRequestHandler):
    """HTTP handler for OAuth callbacks"""
    timeout = 10

    def do_GET(self):
        answer = {key: values[0] for key, values in parse_qs(urlparse(self.path).query).items()}
        if not self.server.receive_callback(answer):
            self.send_response(404)
            self.end_headers()
        elif "code" in answer:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()

            html = _load_callback_html(
                status="success",
                title="Authorization Received - MCPO",
                heading="Authorization Received",
                message="mcpo now signs in to the server. If its tools don't show up, check the application logs.",
                action_text="You can safely close this browser tab and return to your application."
            )
            self.wfile.write(html.encode('utf-8'))
            
        else:
            error_desc = escape(answer.get("error_description") or answer.get("error") or "No code received")
            self.send_response(400)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            
            html = _load_callback_html(
                status="error",
                title="Authorization Failed - MCPO",
                heading="Authorization Failed",
                message=f"The OAuth authorization process encountered an error: {error_desc}",
                action_text="Please close this tab and check the application logs for more details."
            )
            self.wfile.write(html.encode('utf-8'))
            

    def log_message(self, *_):
        pass  # Suppress request logs


class CallbackServer(ThreadingHTTPServer):
    """Local HTTP server for OAuth callbacks, shared by all sign-ins on its port"""
    servers_by_port: Dict[int, "CallbackServer"] = {}

    def __init__(self, port: int):
        super().__init__(("localhost", port), CallbackHandler)
        self.loop = asyncio.get_running_loop()
        self.callbacks: Dict[str, asyncio.Future] = {}
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()
        logger.info("OAuth callback server listening on http://localhost:%s/callback", port)

    @classmethod
    def expect_callback(cls, port: int, state: str) -> asyncio.Future:
        if port not in cls.servers_by_port:
            cls.servers_by_port[port] = cls(port)
        server = cls.servers_by_port[port]
        server.callbacks[state] = server.loop.create_future()
        return server.callbacks[state]

    @classmethod
    def forget_callback(cls, port: int, state: str) -> None:
        server = cls.servers_by_port[port]
        server.callbacks.pop(state, None)
        if not server.callbacks:
            del cls.servers_by_port[port]
            server.shutdown()
            server.server_close()

    def receive_callback(self, answer: Dict[str, str]) -> bool:
        future = self.callbacks.get(answer.get("state", ""))
        if future is None:
            return False
        self.loop.call_soon_threadsafe(lambda: future.done() or future.set_result(answer))
        return True


terminal_lock = asyncio.Lock()


class IssuerBoundOAuthProvider(OAuthClientProvider):
    """Signs in only at the issuer set in the config"""
    configured_issuer: Optional[str] = None

    def _select_authorization_server(self, advertised: List[str]) -> str:
        if self.configured_issuer:
            for issuer in advertised:
                if issuers_match(self.configured_issuer, issuer):
                    return issuer
        return super()._select_authorization_server(advertised)

    def _expected_issuer(self) -> str:
        issuer = super()._expected_issuer()
        client_info = self.context.client_info
        known_issuer = self.configured_issuer or (client_info and client_info.issuer)
        if known_issuer and not issuers_match(known_issuer, issuer):
            message = (
                f"OAuth issuer mismatch for {self.context.server_url}: "
                f"expected {known_issuer}, found {issuer}"
            )
            if self.configured_issuer:
                raise OAuthFlowError(message)
            logger.warning(f"{message}, registering again")
        return issuer

    def get_authorization_code(self, answer: Dict[str, str]) -> Tuple[str, Optional[str]]:
        """Return code and state of a login answer that came from the expected issuer."""
        if "code" not in answer:
            raise OAuthFlowError(f"OAuth error: {answer.get('error', 'no code received')}")
        issuer = self._expected_issuer()
        metadata = self.context.oauth_metadata
        token_host = urlparse(str(metadata.token_endpoint)).netloc if metadata else None
        # The code is safe with the login it came from, any other receiver has to be set in the config
        if (
            "iss" in answer
            and not self.configured_issuer
            and not issuers_match(issuer, answer["iss"])
            and urlparse(answer["iss"]).netloc != token_host
        ):
            raise OAuthFlowError(
                f"{self.context.server_url} sent you to the login of {answer['iss']} "
                f"but names {issuer} as its issuer. Set issuer to {issuer} if you trust it with that login"
            )
        return answer["code"], answer.get("state")

    async def _perform_authorization(self):
        issuer = self.configured_issuer or self.context.client_info.issuer
        server_origin = self.context.get_authorization_base_url(self.context.server_url)
        # Without metadata the SDK would sign in at the MCP server itself
        if (
            issuer
            and not self.context.oauth_metadata
            and not issuers_match(issuer, str(AnyUrl(server_origin)))
        ):
            raise OAuthFlowError(
                f"Could not load the OAuth metadata of {issuer} "
                f"for {self.context.server_url}"
            )
        return await super()._perform_authorization()


async def create_oauth_provider(
    server_name: str,
    mcp_url: str,
    oauth_config: Dict[str, Any],
    storage_type: str = "file"
) -> OAuthClientProvider:
    """Create an OAuth provider for a server"""
    
    # Extract OAuth configuration
    server_url = oauth_config.get("server_url")
    if not server_url:
        raise ValueError(f"OAuth server_url required for {server_name}")
        
    # Build client metadata - only set defaults for required fields
    metadata_dict = dict(oauth_config.get("client_metadata", {}))
    if not metadata_dict.get("client_name"):
        metadata_dict["client_name"] = f"MCPO Client for {server_name}"
    if not metadata_dict.get("redirect_uris"):
        callback_port = oauth_config.get("callback_port", 3030)
        metadata_dict["redirect_uris"] = [f"http://localhost:{callback_port}/callback"]
    if not metadata_dict.get("grant_types"):
        metadata_dict["grant_types"] = ["authorization_code", "refresh_token"]
    if not metadata_dict.get("response_types"):
        metadata_dict["response_types"] = ["code"]
        
    # Don't set scope by default - let dynamic registration handle it
    # Don't set authorization_endpoint or token_endpoint - these are discovered
        
    # Convert redirect_uris to AnyUrl
    redirect_uris = [AnyUrl(uri) for uri in metadata_dict["redirect_uris"]]
    metadata_dict["redirect_uris"] = redirect_uris
    
    client_metadata = OAuthClientMetadata.model_validate(metadata_dict)
    
    # Choose storage backend
    if storage_type == "memory":
        storage = InMemoryTokenStorage(server_name)
    else:
        storage = FileTokenStorage(server_name, [mcp_url, server_url])
    
    # A configured client_id is a pre-registered client
    if metadata_dict.get("client_id"):
        if metadata_dict.get("client_secret") and not metadata_dict.get("issuer"):
            raise ValueError(
                f"OAuth client_metadata for {server_name} has a client_secret but no "
                "issuer. Add the issuer URL of the provider that issued the secret."
            )
        await storage.set_client_info(
            OAuthClientInformationFull.model_validate(metadata_dict)
        )

    # Setup callback handling
    use_loopback = oauth_config.get("use_loopback", True)
    callback_port = oauth_config.get("callback_port", 3030)
    
    if use_loopback:
        # Loopback server for automatic callback handling
        sign_in: Dict[str, Any] = {}

        async def redirect_handler(url: str) -> None:
            state = parse_qs(urlparse(url).query)["state"][-1]
            sign_in["state"] = state
            sign_in["answer"] = CallbackServer.expect_callback(callback_port, state)
            logger.info("Opening browser for OAuth of server %r: %s", server_name, url)
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()

        async def callback_handler() -> Tuple[str, Optional[str]]:
            try:
                answer = await asyncio.wait_for(sign_in["answer"], timeout=300)
                return provider.get_authorization_code(answer)
            except TimeoutError:
                raise TimeoutError("No OAuth callback received within timeout")
            finally:
                CallbackServer.forget_callback(callback_port, sign_in["state"])
    else:
        # Manual copy/paste flow
        login_url = ""

        async def redirect_handler(url: str) -> None:
            nonlocal login_url
            login_url = url

        async def callback_handler() -> Tuple[str, Optional[str]]:
            loop = asyncio.get_running_loop()
            line = loop.create_future()

            def read_callback_url() -> None:
                try:
                    callback_url = input("Paste the callback URL here: ")
                    loop.call_soon_threadsafe(lambda: line.done() or line.set_result(callback_url))
                except Exception as e:
                    error = ConnectionError(f"No terminal to read the callback URL from: {e}")
                    loop.call_soon_threadsafe(lambda: line.done() or line.set_exception(error))

            async with terminal_lock:
                print(f"\n\nPlease visit this URL to authorize {server_name}:\n{login_url}\n")
                threading.Thread(target=read_callback_url, daemon=True).start()
                callback_url = await line
            query = parse_qs(urlparse(callback_url).query)
            return provider.get_authorization_code({key: values[0] for key, values in query.items()})

    provider = IssuerBoundOAuthProvider(
        server_url=server_url,
        client_metadata=client_metadata,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )
    provider.configured_issuer = metadata_dict.get("issuer")
    return provider
