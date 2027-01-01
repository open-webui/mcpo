# OAuth 2.1 Support in MCPO

MCPO now supports OAuth 2.1 client-to-server authentication for MCP servers that require it. This enables secure authentication with servers using the Authorization Code flow with refresh tokens.

## Features

- **OAuth 2.1 Authorization Code Flow**: Full support for the modern OAuth 2.1 standard
- **Automatic Token Refresh**: Tokens are automatically refreshed when they expire
- **Persistent Token Storage**: Tokens can be stored in memory or on disk
- **Browser-based Authorization**: Automatically opens browser for user authorization
- **Loopback Callback Server**: Built-in HTTP server for catching OAuth callbacks

## Configuration

### Basic OAuth Configuration (Recommended)

MCPO defaults to **dynamic client registration** for maximum compatibility. Most OAuth servers only need minimal configuration:

```json
{
  "mcpServers": {
    "my-oauth-server": {
      "type": "streamable-http",
      "url": "http://localhost:8000/mcp",
      "oauth": {
        "server_url": "http://localhost:8000"
      }
    }
  }
}
```

This minimal configuration allows MCPO to:
- Automatically discover OAuth endpoints from `/.well-known/oauth-authorization-server`
- Perform dynamic client registration with the server
- Use server-provided scopes and configuration

### Static Client Configuration (Legacy Servers)

For servers that don't support dynamic client registration, register a client with the provider and put its client ID and secret into the client metadata:

```json
{
  "mcpServers": {
    "legacy-oauth-server": {
      "type": "streamable-http",
      "url": "http://localhost:8000/mcp", 
      "oauth": {
        "server_url": "http://localhost:8000",
        "storage_type": "file",
        "client_metadata": {
          "client_id": "your-client-id",
          "client_secret": "your-client-secret",
          "issuer": "https://auth.example.com",
          "token_endpoint_auth_method": "client_secret_post",
          "client_name": "My MCPO Client",
          "redirect_uris": ["http://localhost:3030/callback"],
          "grant_types": ["authorization_code", "refresh_token"],
          "response_types": ["code"]
        }
      }
    }
  }
}
```

`issuer` is required when you set a `client_secret`. It is the URL of the provider that gave you the secret, and mcpo signs in with this client only there. Use the exact `issuer` value from the provider's metadata, which most providers publish at `/.well-known/oauth-authorization-server` or `/.well-known/openid-configuration`. If the MCP server does not name a provider, use your `server_url` without the path.

mcpo only sends the secret when `token_endpoint_auth_method` is set, to `client_secret_post` or `client_secret_basic`, depending on what the provider accepts.

When you remove a client from the config, also delete the saved files in `~/.mcpo/tokens/`. mcpo keeps using the saved client otherwise.

> ⚠️ **Important**: Avoid hardcoding `scope`, `authorization_endpoint`, or `token_endpoint` in your configuration. These should be automatically discovered from the server's OAuth metadata during the flow.

## OAuth Configuration Options

### Required Fields

- `server_url`: The base URL of the OAuth server (without `/mcp` endpoint)

### Optional Fields

- `callback_port`: Port for the local callback server (default: 3030)
- `use_loopback`: Whether to use automatic browser flow (default: true)
- `storage_type`: Where to store tokens - "memory" or "file" (default: "file")
- `client_metadata`: OAuth client registration metadata

### Client Metadata Fields (for static registration only)

- `client_id`: ID of a client registered with the provider. When set, mcpo uses it and skips dynamic registration
- `client_secret`: Secret of that client, if the provider issued one
- `issuer`: URL of the provider that issued the client (required with `client_secret`). Also set it in these cases:
  - The login server is closer to mcpo than the MCP server, such as in your internal network or on the same machine
  - mcpo says that the server names another issuer than its login
- `client_name`: Display name for your client
- `redirect_uris`: List of allowed redirect URIs
- `grant_types`: OAuth grant types to request (typically `["authorization_code", "refresh_token"]`)
- `response_types`: OAuth response types to accept (typically `["code"]`)
- `token_endpoint_auth_method`: How to authenticate with the token endpoint (required with `client_secret`)

**Fields handled automatically (don't set these):**
- `scope`: Automatically provided by the server during dynamic registration
- `authorization_endpoint`: Discovered from server metadata
- `token_endpoint`: Discovered from server metadata

## How It Works

1. **Metadata Discovery**: MCPO automatically discovers OAuth endpoints from the server's `/.well-known/oauth-authorization-server` metadata
2. **Dynamic Registration**: If supported, MCPO registers itself as a client with the OAuth server
3. **Token Check**: MCPO checks for existing valid tokens for this server
4. **Authorization Flow**: If no valid tokens exist, MCPO:
   - Opens your browser to the authorization URL
   - Starts a local HTTP server to receive the callback
   - Exchanges the authorization code for tokens
5. **Token Storage**: Tokens are stored securely:
   - **File storage**: In `~/.mcpo/tokens/` directory
   - **Memory storage**: Only for the duration of the session
6. **Token Refresh**: When tokens expire, MCPO automatically refreshes them using the refresh token
7. **Authentication**: All requests to the MCP server include the access token

## Storage Types

### File Storage (Recommended)
- Tokens persist between MCPO restarts
- Stored in `~/.mcpo/tokens/` with per-server isolation
- A saved sign-in belongs to the name and the address of a server, so you sign in again after you change one of them
- Each server gets its own token file based on a hash of the server name and address

### Memory Storage
- Tokens only exist for the current session
- Lost when MCPO restarts
- Useful for testing or temporary sessions

## Authorization Flows

### Automatic Browser Flow (Default)
When `use_loopback` is `true`:
1. MCPO opens your default browser to the authorization page
2. After you authorize, you're redirected to `http://localhost:PORT/callback`
3. MCPO's built-in server captures the authorization code
4. The browser shows a success message

### Manual Copy/Paste Flow
When `use_loopback` is `false`:
1. MCPO prints the authorization URL
2. You manually open the URL in a browser
3. After authorization, you copy the full callback URL
4. You paste it back into MCPO when prompted

## Server Support

OAuth authentication is supported for:
- ✅ `streamable-http` servers
- ❌ `sse` servers (not currently supported)
- ❌ `stdio` servers (OAuth not applicable)

## Security Considerations

1. **Token Storage**: File-based tokens are stored in plaintext. For production use, consider implementing encrypted storage
2. **Redirect URIs**: Always use `localhost` for development. For production, use HTTPS URLs
3. **Scopes**: Only request the minimum scopes necessary for your use case
4. **Token Expiry**: Tokens are automatically refreshed, but expired tokens are not automatically deleted

## Troubleshooting

### "OAuth server_url required"
Ensure your configuration includes the `server_url` field in the `oauth` section.

### "has a client_secret but no issuer"
Add the `issuer` to the `client_metadata`, see [Static Client Configuration](#static-client-configuration-legacy-servers).

### "OAuth issuer mismatch"
The MCP server does not use the provider in your `issuer`, so mcpo does not sign in. The error shows both URLs. Compare them for a typo or a missing slash at the end. If your value is right, check why the server changed before you update it. Without an `issuer` in the config this is only a warning, and mcpo registers again.

### "Could not load the OAuth metadata"
The provider returned no metadata, so mcpo does not know its sign-in page and stops. Try again later, or check the `issuer`.

### Browser doesn't open
Check that `use_loopback` is set to `true` and that your system has a default browser configured.

### "No authorization code found"
If using manual flow, ensure you're copying the complete callback URL including all query parameters.

### Port already in use
Change the `callback_port` to an available port number.

### Tokens not persisting
Ensure `storage_type` is set to `"file"` and that MCPO has write permissions to `~/.mcpo/tokens/`.

## Example: Testing OAuth

1. Create a config file with OAuth settings:
```json
{
  "mcpServers": {
    "test-oauth": {
      "type": "streamable-http",
      "url": "http://localhost:8000/mcp",
      "oauth": {
        "server_url": "http://localhost:8000",
        "storage_type": "file"
      }
    }
  }
}
```

2. Start MCPO:
```bash
mcpo --config config_oauth.json
```

3. MCPO will:
   - Open your browser for authorization
   - Capture the callback
   - Store tokens
   - Connect to the MCP server

4. Subsequent connections will reuse the stored tokens

## Implementation Details

The OAuth implementation uses the Python MCP SDK's built-in `OAuthClientProvider` which handles:
- PKCE (Proof Key for Code Exchange) when required
- Token refresh logic
- Authorization header injection
- Dynamic client registration (if supported by server)

Tokens are bound to individual server instances and isolated from each other, ensuring that each OAuth-enabled server maintains its own authentication session.