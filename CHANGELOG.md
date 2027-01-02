# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] - 2027-01-02

### Changed

* 🏷️ **Tools With Braces in Their Name**: mcpo now skips any MCP server tool whose name contains "{" or "}" and logs a warning with the tool name. mcpo still loads all other tools on that server as before.

## [0.1.1] - 2027-01-02

### Fixed

* 📦 **mcpo on PyPI**: 0.1.0 could not be published to PyPI, so "pip" and "uvx" still installed 0.0.25. This version has the same code as 0.1.0. It contains breaking changes, so read the [release notes of 0.1.0](https://github.com/open-webui/mcpo/releases/tag/v0.1.0) before you update.

## [0.1.0] - 2027-01-02

### Added

* ⚖️ **MAX_MESSAGE_SIZE_MB**: This new environment variable sets how large a tool call and the result of a remote server can be. The default is 20 MB. Set it before you start mcpo.

### Changed

* 🔑 **Sign In Again to Servers with OAuth (Breaking)**: Sign in once more to every server with "oauth" in your config file. If "oauth" is not in there, you have nothing to do.

  **On your own computer**: Update and start mcpo. Sign in within 5 minutes on the page that opens in your browser. Done.

  **In Docker**:
  1. Add `"use_loopback": false` to the "oauth" block in your config file.
  2. Stop mcpo and run this with the path of your config file:
     ```bash
     docker run --rm -it --pull always -v mcpo-data:/home/mcpo/.mcpo -v /path/to/config.json:/config.json ghcr.io/open-webui/mcpo:main --config /config.json
     ```
  3. Open the link it shows and sign in. Your browser then shows an error page, which is normal. Copy the address of that page, paste it into the window with mcpo and press Enter.
  4. When you see "Successfully connected to", press Ctrl+C. Start mcpo as always, but add "-v mcpo-data:/home/mcpo/.mcpo".

  If the tools are missing in Open WebUI afterwards, restart it. To be able to go back to 0.0.25, copy "~/.mcpo/tokens" before you update.
* 🏠 **New Address, New Sign-In**: When you change the address of a server with OAuth, mcpo now asks you to sign in again. The sign-in for the earlier address stays in "~/.mcpo/tokens/" until you delete it.
* 📏 **Size Limit for Calls and Results (Breaking)**: This only affects you if a tool call or the result of a remote server is larger than 20 MB or has more than 1,000,000 values, such as numbers or texts. Such a call now fails, and a call that is too large gets status 413. Set "MAX_MESSAGE_SIZE_MB" to a higher number to raise both limits. Results of local servers have no size limit. A result above the limit from an SSE server also ends the other running calls to that server. A server handles up to five calls of 20 MB at once and answers further calls above 100 kB with status 503. A call counts until its tool answers, even after the caller has hung up.
* 🛂 **Login Servers in an Internal Network Need an Issuer (Breaking)**: This only affects you if your MCP server is on the internet and its login server is in your internal network or on the mcpo machine, or if the server names an issuer that differs from its login server. mcpo then does not sign in until you add "issuer" to the OAuth "client_metadata". The error says what to add, and the OAuth guide explains the setting.
* 📐 **Limits for Extreme Tools and Calls**: When repeated shared definitions in the tools of one server add up to more than 20,000 fields, its later tools show fewer details. An argument with more than 1,000 alternatives accepts any value. A call with several hundred thousand objects gets status 413 when the tool describes the fields of each object. JSON in a text result with more than 2,500,000 values comes back as text. Tools with a name above 10,000 characters are left out.
* ⏳ **Slow Servers Connect in the Background**: mcpo now connects all servers in the config file at the same time and waits up to 60 seconds for them. A server that needs longer answers with status 503 until it is ready. Open WebUI can miss its tools until you save the tool server connections again or restart Open WebUI. A server that needs another one from the same config file to be running first can now fail at the start.
* 🔂 **Failed Calls Run Once**: mcpo no longer repeats a tool call when a remote server answers with a status such as 500 or 502 or drops the connection, because the tool may already have run. The next call gets a new connection.
* 🔄 **Changed Servers Stay Available with Hot Reload**: With "--hot-reload", the old version of a changed server keeps answering until the new one is connected. If the new one never connects, the old one stays, so remove a server from the config file to stop it at once. Calls that are still running on a changed or removed server get 30 seconds to finish.
* 🛑 **30 Seconds for Running Calls at Shutdown**: Running tool calls now get up to 30 seconds to finish when you stop mcpo, where they had no time limit, and mcpo also stops when a server hangs.
* 🤫 **API Key Hidden from Local Servers**: Local servers no longer see the "MCPO_API_KEY" environment variable of mcpo.
* 📨 **Only JSON Arguments**: Tool arguments sent with another content type now get status 415. Calls without a content type still work.
* 📌 **Tested Library Versions Only**: mcpo now only installs the minor versions of "mcp", "httpx" and "httpcore" that it was tested with.
* 🔌 **New Connections After One Second**: mcpo keeps an idle connection to a remote server for one second, because a call sent while the server closes the connection would fail. Calls further apart take about 0.1 seconds longer over a slow line.
* 🧪 **"Try It Out" Behind a Proxy**: With specific origins in "--cors-allow-origins" and a proxy that changes the host name, "Try it out" on the docs page can get status 403 for tools without arguments. Add the address of the docs page to "--cors-allow-origins" in that case.
* 📜 **Clearer Logs**: Further lines of a log message are now indented, so text from a server no longer looks like a line of mcpo. Messages above 20,000 characters are shortened in the middle. The "Server Startup Summary" is gone, and each server logs its own result.
* 🧹 **Smaller Changes**: The answer with status 422 for wrong arguments has a slightly different shape and lists at most 20 errors, and the API description no longer lists that status. Servers that start the same package with "npx" start one after another, because starting them together could break the installation. The undocumented setting "client_header_forwarding" had no effect and is gone.

### Fixed

* 🚀 **One Hanging Server Blocked the Start**: When a server in the config file never answered, mcpo accepted no requests for at least five minutes, not even for the other servers. The other servers now work after 60 seconds at most, and mcpo gives up on the hanging one after 10 minutes.
* 🤝 **One Failed Call Ended Other Calls**: When a remote server answered one call with an error, the other running calls to that server failed too. Now only that call fails.
* 💥 **Crashes from Very Large Calls and Results**: A very large tool call or result could use up the memory and stop mcpo for everybody. mcpo now refuses it with an error that names the setting to change.
* 🧩 **One Broken Tool Stopped Its Server**: A tool with a description that mcpo cannot read is now left out with a warning in the log, and the other tools of the server load. Tools with arguments named "model_config" or "model_dump" now work.
* ⏱️ **Calls Waited for a Server That Was Gone**: When a remote server stops during a tool call, the caller now gets an error within seconds, where the call kept waiting.
* 🔐 **Unreadable Errors with --strict-auth**: A website you allowed in "--cors-allow-origins" can now read why mcpo refused its API key, where the browser only showed a network error.
* 📄 **Tools Missing from Long Tool Lists**: When a server sends its tools in several pages, mcpo now shows the tools of all pages, where it only showed those of the first page.
* 🔡 **Lowercase "bearer" with --strict-auth**: With "--strict-auth", mcpo now accepts "Bearer" and "Basic" in any letter case in the Authorization header, where it refused a correct key sent with "bearer".
* 🪟 **Config Files Saved on Windows**: mcpo now starts when an editor saved the config file as "UTF-8 with BOM", and it reads special characters such as "ü" correctly on Windows. The config file must be saved as UTF-8.

## [0.0.25] - 2026-12-31

### Changed

* 🏷️ **Tools With ".." in Their Name**: mcpo now leaves out a tool when one part of its name between slashes is "..", also in an encoded form, and logs a warning with the name. Names such as "list..all" work as before.
* 📐 **Limit for Very Large Tools**: The text of shared definitions in a tool now counts towards the limit of 5,000 parts, one part for every 1,000 characters. The limit now also covers lists, objects and choices that are written out in the tool, and past it they accept any value. Simple arguments are still checked there, and required arguments stay required. A tool that was close to the limit in 0.0.24 can now be past it.

### Fixed

* 📦 **Complete Tool Results**: mcpo now returns all fields of a tool result, where it dropped fields that the tool had not announced and fields that were null. A call also no longer fails when the result does not match the format the tool announced.

## [0.0.24] - 2026-12-30

### Changed

* 🔑 **OAuth Client Secrets Need an Issuer (Breaking)**: A server with its own "client_id" and "client_secret" in the OAuth "client_metadata" now also needs "issuer", the URL of the provider that issued them. Without it, mcpo does not connect to that server and the error says what to add. mcpo only sends the secret when "token_endpoint_auth_method" is set, so set it to "client_secret_post" or "client_secret_basic" as well. Servers without a "client_secret" in the config need no change. The OAuth guide has a full example.
* 🛂 **Sign-In Only at the Configured Issuer**: With "issuer" set, mcpo signs in only at that provider. If the server names another provider, mcpo stops with an error that shows both URLs. For clients that mcpo registered itself, mcpo logs a warning when the provider changes.
* 🧹 **Saved OAuth Clients**: mcpo keeps using a saved client after you remove it from the config, so also delete its files in "~/.mcpo/tokens/".
* 📐 **Limit for Very Large Tool Schemas**: mcpo now stops following references in the schema of a tool after 5,000 parts and accepts any value or none in their place. Smaller schemas work as before.
* 🌐 **CORS Credentials**: mcpo now accepts credentials from other websites only when "--cors-allow-origins" names specific origins. With the default, which allows every origin, it no longer does.
* 📌 **Newer MCP SDK**: mcpo now needs MCP SDK 1.30.0 or newer.

## [0.0.23] - 2026-12-18

### Changed

* 🧹 **ReDoc Page Removed (Breaking)**: The ReDoc page at "/redoc" is gone, so use the Swagger page at "/docs", which shows the same tools and can also run them.
* 🔒 **Hardened Docs Page**: The Swagger page at "/docs" now escapes the server name it shows in its title.

## [0.0.22] - 2026-11-29

### Added

* 📏 **Value Limits in the OpenAPI Spec**: Tool arguments with a minimum or maximum, a length range, a text pattern or a list size limit now show those limits in the spec, so models can send values the tool accepts.

### Fixed

* 🚫 **Null Tool Arguments Reach the Server**: A tool argument sent as null now reaches the MCP server as null, where mcpo used to drop it and the server silently used its default value instead.
* 🏷️ **Version Tags for Docker Images**: Each release now also publishes Docker images tagged with its version, such as "0.0.22" and "0.0", where only main, dev, latest and commit tags were published.
* 📝 **Release Notes Line Breaks**: Release notes on GitHub now show their line breaks, where they showed one long line full of "%0A".

## [0.0.21] - 2026-11-25

### Added

* 📁 **Working Directory for Local Servers**: A local server in the config file can now set "cwd" to the folder it should start in, so servers that read files or scripts by relative path work no matter where mcpo is launched from.
* 🔑 **API Key from an Environment Variable**: The API key can now come from the "MCPO_API_KEY" environment variable, which keeps it out of the process list; "--api-key" still works and wins when both are set.
* 📦 **Embedded Resources, Audio and Resource Links in Tool Results**: Tools that return a file, audio or a resource link now give the model the actual content, with text as text, binary data and audio as data URLs and links as their URL, where mcpo used to return a placeholder or drop the result.
* 📋 **Allowed Values in the OpenAPI Spec**: Tool arguments limited to a fixed set of values now list those values in the spec, so models pick a valid one, and a value outside the list gets a 422 that names the allowed values.
* ⚠️ **Warning for --strict-auth without an API Key**: mcpo now warns at startup when "--strict-auth" is set without an API key, since the flag has no effect on its own.
* 🛡️ **Security Policy**: The repository now has a security policy that explains the threat model and how to report a vulnerability.

### Changed

* 🏠 **Listens on Localhost by Default (Breaking)**: mcpo now listens on 127.0.0.1 unless "--host" is passed, so a bare-metal mcpo reached from another machine or from a Docker container such as Open WebUI now needs "--host 0.0.0.0"; the Docker image still listens on all interfaces.
* 👤 **Docker Image Runs as a Non-Root User (Breaking)**: The image now runs mcpo and its MCP servers as the unprivileged "mcpo" user (uid 1000), OAuth tokens saved to file move from "/root/.mcpo" to "/home/mcpo/.mcpo", existing token volumes need "chown -R 1000:1000", and mounted files must be readable by uid 1000.
* 🤫 **Tool Arguments Kept out of the Default Logs**: Tool calls are still logged, but their arguments, which can contain secrets, now only appear with "--log-level DEBUG".
* 🔒 **Hardened Authentication and OAuth Storage**: API key and Basic auth checks now take the same time whether a guess is close or not, the OAuth token folder is readable only by the user running mcpo, and the OAuth callback page escapes the error text it shows.
* 📌 **MCP SDK Kept Below Version 2**: mcpo now requires an MCP SDK release below 2.0, so new installs no longer pull a major version it does not support yet.
* ⬆️ **Refreshed Dependencies**: All locked dependencies, which the Docker image installs, are on their latest releases within the supported versions, picking up upstream security fixes.

### Fixed

* 🐳 **Docker Image and Newer FastAPI Crashes**: The Docker image builds from the lock file again and starts, and mcpo no longer crashes at startup with newer FastAPI releases, while "--ssl-certfile" and "--ssl-keyfile" keep working.
* 🔁 **Reconnect After an MCP Server Restart**: Tool calls now reconnect when a remote MCP server restarts or expires the session, where they used to fail until mcpo was restarted.
* 🔌 **Tool Calls No Longer Hang on Server Errors**: A 502 or similar failure from a remote MCP server no longer leaves tool calls waiting forever, and calls work again once the server recovers.
* 🧩 **Complex Tool Schemas Load**: Tools whose schemas use tuple-style arrays, references to other parts of the schema, types that refer to themselves or to the root, or true and false in place of a sub-schema now load, where they used to stop the server from loading.
* 🔄 **Hot Reload Reliability**: With "--hot-reload", removed and changed servers stop answering right away, an invalid edit is rejected with the same error as at startup, a failed reload leaves every server running as before, and the old process of a changed or removed server is stopped.
* 🔐 **Pre-Registered OAuth Clients**: A "client_id" and "client_secret" set in the OAuth client metadata are now used, where mcpo always tried dynamic client registration.
* 🧯 **Tool Error Messages**: Errors from a tool now reach the caller with their real message, where they were reported as "Unexpected error".
* 🛑 **Clean Shutdown**: Stopping mcpo no longer logs an error traceback, and it closes every MCP server it started.
* 🪪 **License in Package Metadata**: The package metadata now states the MIT license.

## [0.0.20] - 2026-02-27

### Added

* 🔁 **MCP Connection Manager with Auto-Reconnect**: Introduced MCPConnectionManager to manage the full lifecycle of MCP client sessions and transports. Connections that drop due to a ClosedResourceError are now automatically re-established and retried transparently, eliminating manual restarts for intermittent server disconnects.
* 🔄 **Automatic Retry on Closed Sessions**: Tool calls that encounter a ClosedResourceError will now automatically reconnect to the MCP server and retry the call, providing resilient end-to-end execution without user intervention.

### Changed

* 🧩 **Normalized disabledTools Configuration Key**: The disabled tools setting now accepts both camelCase (disabledTools) and snake_case (disabled_tools) in the config file for backwards compatibility and consistency with other configuration keys.
* 🧹 **Simplified Tool Handler Architecture**: Refactored get_tool_handler to remove the session parameter and nested factory functions in favor of a cleaner design that resolves the session from the request app state at call time, enabling reconnect-aware tool execution.
* 🛡️ **Guarded Lifespan Startup During Hot Reload**: The reload handler now checks for the presence of an async context manager before awaiting sub-app lifespan startup, preventing errors when lifespan context is unavailable.

### Fixed

* 🪛 **Fixed Erroneous Validation Raise in disabledTools**: Removed a misplaced raise statement in validate_server_config that would always throw an error after validating disabled_tools, even when the configuration was correct.
* 🧯 **Graceful Handling of asyncio.CancelledError**: Added explicit CancelledError handling during server creation and lifespan startup to properly roll back routes and log errors instead of crashing silently.

## [0.0.19] - 2025-10-14

### Fixed

* 🔁 **Reverted Client Header Forwarding**: Reverted changes introduced in 0.0.18.

## [0.0.18] - 2025-10-14

### Added

* 🧩 **OAuth Support for Streamable HTTP Servers**: Introduced full OAuth 2.0 support with dynamic client registration for 'streamable_http' MCP servers. This enables secure, standards-compliant authentication flows for both user and service clients.
* 🔧 **Configurable Disabled Tools**: Added 'disabled_tools' option in server configuration, allowing selective disabling of specific tools without modifying code. Useful for managing staged rollouts or limited-access environments.
* 🧠 **Adjustable Log Level at Runtime**: Logging verbosity can now be adjusted dynamically, giving operators finer control over monitoring and debugging noise without requiring restarts.
* 🔁 **Client Header Forwarding**: Added automatic forwarding of client HTTP headers to MCP backends—enabling trace propagation, correlation IDs, and richer observability in distributed environments.
* 🛤️ **Support for Custom Path Prefixes**: Servers can now run under a custom path prefix, allowing flexible deployment within multi-service gateways or reverse proxy environments.
* 📄 **Root Path Documentation**: Added documentation describing behavior and configuration for root path handling in multi-app or nested setups.

### Changed

* 🧰 **Refactored Connection Timeout Defaults**: Connection timeout is now set to 'None' by default to prevent premature disconnects during long-running or streaming tasks.
* 🧹 **Removed Deprecated Python Version Tagging**: Dropped explicit Python version tagging; the project now officially supports Python 3.11 and above without manual tagging overhead.

### Fixed

* 🪛 **Improved Hot Reload Lifespan Tracking**: Fixed an issue where sub-applications created during hot reloads were not properly initialized or cleaned up—ensuring stable lifecycle management during dynamic reconfiguration.
* 🔗 **Symlink Handling in Config Watcher**: Resolved a bug where configuration symlinks were not updating correctly on modification; watcher now tracks and reloads the proper file path automatically.

## [0.0.17] - 2025-07-22

### Added

- 🔄 **Hot Reload Support for Configuration Files**: Added \`--hot-reload\` flag to watch your config file for changes and dynamically reload MCP servers without restarting the application—enabling seamless development workflows and runtime configuration updates.
- 🤫 **HTTP Request Filtering for Cleaner Logs**: Added configurable log filtering to reduce noise from frequent HTTP requests, making debugging and monitoring much clearer in production environments.

### Changed

- ⬆️ **Updated MCP Package to v1.12.1**: Upgraded MCP dependency to resolve compatibility issues with Pydantic and improve overall stability and performance.
- 🔧 **Normalized Streamable HTTP Configuration**: Streamlined configuration syntax for streamable-http servers to align with MCP standards while maintaining backward compatibility.

## [0.0.16] - 2025-07-02

### Added

- 🔁 **Enhanced Endpoint Support for Arbitrary Return Types**: Endpoints can now return any JSON-serializable value—removing limitations on tool outputs and enabling support for more diverse workflows, including advanced data structures or dynamic return formats.
- 🪵 **Improved Log Clarity with Streamlined Print Trace Output**: Internal logging has been upgraded with more structured and interpretable print traces, giving users clearer visibility into backend tool behavior and execution flow—especially helpful when debugging multi-agent sequences or nested toolchains.

### Fixed

- 🔄 **Resolved Infinite Loop Edge Case in Custom Schema Inference**: Fixed a bug where circular references ($ref) caused schema processing to hang or crash in rare custom schema setups—ensuring robust and reliable auto-documentation even for deeply nested models.

## [0.0.15] - 2025-06-06

### Added

- 🔐 **Support for Custom Headers in SSE and Streamable Http MCP Connections**: You can now pass custom HTTP headers (e.g., for authentication tokens or trace IDs) when connecting to SSE or streamable_http servers—enabling seamless integration with remote APIs that require secure or contextual headers.
- 📘 **MCP Server Instructions Exposure**: mcpo now detects and exposes instructions output by MCP tools, bringing descriptive setup guidelines and usage help directly into the OpenAPI schema—so users, UIs, and LLM agents can better understand tool capabilities with zero additional config.
- 🧪 **MCP Exception Stacktrace Printing During Failures**: When a connected MCP server raises an internal error, mcpo now displays the detailed stacktrace from the tool directly in the logs—making debugging on failure dramatically easier for developers and MLops teams working on complex flows.

### Fixed

- 🧽 **Corrected Handling of Underscore Prefix Parameters in Pydantic Modes**: Parameters with leading underscores (e.g. _token) now work correctly without conflict or omission in auto-generated schemas—eliminating validation issues and improving compatibility with tools relying on such parameter naming conventions.

## [0.0.14] - 2025-05-11

### Added

- 🌐 **Streamable HTTP Transport Support**: mcpo now supports MCP servers using the Streamable HTTP transport. This allows for more flexible and robust communication, including session management and resumable streams. Configure via CLI with '--server-type "streamable_http" -- <URL>' or in the config file with 'type: "streamable_http"' and a 'url'.

## [0.0.13] - 2025-05-01

### Added

- 🧪 **Support for Mixed and Union Types (anyOf/nullables)**: mcpo now accurately exposes OpenAPI schemas with anyOf compositions and nullable fields.
- 🧷 **Authentication-Required Docs Access with --strict-auth**: When enabled, the new --strict-auth option restricts access to both the tool endpoints and their interactive documentation pages—ensuring sensitive internal services aren’t inadvertently exposed to unauthenticated users or LLMs.
- 🧬 **Custom Schema Definitions for Complex Models**: Developers can now register custom BaseModel schemas with arbitrary nesting and field variants, allowing precise OpenAPI representations of deeply structured payloads—ensuring crystal-clear docs and compatibility for multi-layered data workflows.
- 🔄 **Smarter Schema Inference Across Data Types**: Schema generation has been enhanced to gracefully handle nested unions, nulls, and fallback types, dramatically improving accuracy in tools using variable output formats or flexible data contracts.

## [0.0.12] - 2025-04-14

### Fixed

- ⏳ **Disabled SSE Read Timeout to Prevent Inactivity Errors**: Resolved an issue where Server-Sent Events (SSE) MCP tools would unexpectedly terminate after 5 minutes of no activity—ensuring durable, always-on connections for real-time workflows like streaming updates, live dashboards, or long-running agents.

## [0.0.11] - 2025-04-12

### Added

- 🌊 **SSE-Based MCP Server Support**: mcpo now supports SSE (Server-Sent Events) MCP servers out of the box—just pass 'mcpo --server-type "sse" -- http://127.0.0.1:8001/sse' when launching or use the standard "url" field in your config for seamless real-time integration with streaming MCP endpoints; see the README for full examples and enhanced workflows with live progress, event pushes, and interactive updates.

## [0.0.10] - 2025-04-10

### Added

- 📦 **Support for --env-path to Load Environment Variables from File**: Use the new --env-path flag to securely pass environment variables via a .env-style file—making it easier than ever to manage secrets and config without cluttering your CLI or exposing sensitive data.
- 🧪 **Enhanced Support for Nested Object and Array Types in OpenAPI Schema**: Tools with complex input/output structures (e.g., JSON payloads with arrays or nested fields) are now correctly interpreted and exposed with accurate OpenAPI documentation—making form-based testing in the UI smoother and integrations far more predictable.
- 🛑 **Smart HTTP Exceptions for Better Debugging**: Clear, structured HTTP error responses are now automatically returned for bad requests or internal tool errors—helping users immediately understand what went wrong without digging through raw traces.

### Fixed

- 🪛 **Fixed --env Flag Behavior for Inline Environment Variables**: Resolved issues where the --env CLI flag silently failed or misbehaved—environment injection is now consistent and reliable whether passed inline with --env or via --env-path.

## [0.0.9] - 2025-04-06

### Added

- 🧭 **Clearer Docs Navigation with Path Awareness**: Optimized the /docs and /[tool]/docs pages to clearly display full endpoint paths when using mcpo --config, making it obvious where each tool is hosted—no more guessing or confusion when running multiple tools under different routes.
- 🛤️ **New --path-prefix Option for Precise Routing Control**: Introduced optional --path-prefix flag allowing you to customize the route prefix for all mounted tools—great for integrating mcpo into existing infrastructures, reverse proxies, or multi-service APIs without route collisions.
- 🐳 **Official Dockerfile for Easy Deployment**: Added a first-party Dockerfile so you can containerize mcpo in seconds—perfect for deploying to production, shipping models with standardized dependencies, and running anywhere with a consistent environment.

## [0.0.8] - 2025-04-03

### Added

- 🔒 **SSL Support via '--ssl-certfile' and '--ssl-keyfile'**: Easily enable HTTPS for your mcpo servers by passing certificate and key files—ideal for securing deployments in production, enabling encrypted communication between clients (e.g. browsers, AI agents) and your MCP tools without external proxies.

## [0.0.7] - 2025-04-03

### Added

- 🖼️ **Image Content Output Support**: mcpo now gracefully handles image outputs from MCP tools—returning them directly as binary image content so users can render or download visuals instantly, unlocking powerful new use cases like dynamic charts, AI art, and diagnostics through any standard HTTP client or browser.

## [0.0.6] - 2025-04-02

### Added

- 🔐 **CLI Auth with --api-key**: Secure your endpoints effortlessly with the new --api-key option, enabling basic API key authentication for instant protection without custom middleware or external auth systems—ideal for public or multi-agent deployments.
- 🌐 **Flexible CORS Access via --cors-allow-origins**: Unlock controlled cross-origin access with the new --cors-allow-origins CLI flag—perfect for integrating mcpo with frontend apps, remote UIs, or cloud dashboards while maintaining CORS security.

### Fixed

- 🧹 **Cleaner Proxy Output**: Dropped None arguments from proxy requests, resulting in reduced clutter and improved interoperability with servers expecting clean inputs—ensuring more reliable downstream performance with MCP tools.
