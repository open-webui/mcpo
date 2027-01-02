import contextlib
import logging
import json
import math
import os
import traceback
from collections import Counter
from typing import (
    Annotated,
    Any,
    Dict,
    ForwardRef,
    List,
    Literal,
    Optional,
    Type,
    Union,
)
from urllib.parse import urlsplit

from anyio import ClosedResourceError
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect

from mcp import types
from mcp.types import (
    CallToolResult,
    PARSE_ERROR,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    INVALID_PARAMS,
    INTERNAL_ERROR,
)

from mcp.shared.exceptions import McpError

from pydantic import BaseModel, FailFast, Field, ValidationError, create_model
from pydantic.fields import FieldInfo
from pydantic_core import to_json

MCP_ERROR_TO_HTTP_STATUS = {
    PARSE_ERROR: 400,
    INVALID_REQUEST: 400,
    METHOD_NOT_FOUND: 404,
    INVALID_PARAMS: 422,
    INTERNAL_ERROR: 500,
}

SCHEMA_CONSTRAINT_KEYS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
    "uniqueItems",
)

MAX_SCHEMA_PROPERTIES = 5_000
MAX_REPEATED_PROPERTIES = 20_000
MAX_UNION_OPTIONS = 1_000
MAX_ARGUMENT_ERRORS = 20
try:
    MAX_MESSAGE_SIZE_MB = float(os.getenv("MAX_MESSAGE_SIZE_MB") or 20)
except ValueError:
    MAX_MESSAGE_SIZE_MB = 0
if not 0 < MAX_MESSAGE_SIZE_MB < math.inf:
    raise ValueError("MAX_MESSAGE_SIZE_MB must be a number above 0, such as 20")
MAX_MESSAGE_BYTES = int(MAX_MESSAGE_SIZE_MB * 1_000_000)
MAX_RUNNING_ARGUMENT_BYTES = 5 * MAX_MESSAGE_BYTES
MAX_MESSAGE_VALUES = max(1_000_000, MAX_MESSAGE_BYTES // 20)
MAX_RESULT_VALUES = 5 * MAX_MESSAGE_VALUES // 2
MAX_ARGUMENT_PROPERTIES = 3_000_000

logger = logging.getLogger(__name__)


# python-sdk's StreamableHTTPTransport synthesizes this exact error on ANY
# HTTP 404 response, discarding whatever JSON-RPC error body the server sent
# (see _send_session_terminated_error in mcp/client/streamable_http.py). Note
# it hardcodes a bare positive 32600, not the negative -32600 that
# mcp.types.INVALID_REQUEST holds per the JSON-RPC spec — matching against
# INVALID_REQUEST here would never fire.
_SESSION_TERMINATED_CODE = 32600
_SESSION_TERMINATED_MESSAGE = "Session terminated"


def _is_session_terminated(exc: McpError) -> bool:
    """True only for the client-synthesized 404-on-existing-session signal —
    never a real tool-level or server-originated JSON-RPC error."""
    return (
        exc.error.code == _SESSION_TERMINATED_CODE
        and exc.error.message == _SESSION_TERMINATED_MESSAGE
    )


def pop_http_status(exc: McpError) -> Optional[int]:
    """Return the HTTP status a call within a session failed with, and remove it from the error."""
    data = exc.error.data
    if not isinstance(data, dict) or "mcpo_status" not in data:
        return None
    exc.error.data = data.get("data")
    return data["mcpo_status"]


def normalize_server_type(server_type: str) -> str:
    """Normalize server_type to a standard value."""
    if server_type in ["streamable_http", "streamablehttp", "streamable-http"]:
        return "streamable-http"
    return server_type


def parse_number(text: str) -> Optional[float]:
    number = float(text)
    return number if math.isfinite(number) else None


def process_tool_response(result: CallToolResult) -> list:
    """Universal response processor for all tool endpoints"""
    response = []
    used_values = 0
    for content in result.content:
        if isinstance(content, types.TextContent):
            text = content.text
            value_count = count_json_values(text.encode(errors="replace")) if isinstance(text, str) else 0
            if isinstance(text, str) and used_values + value_count <= MAX_RESULT_VALUES:
                used_values += value_count
                try:
                    text = json.loads(text, parse_constant=lambda _: None, parse_float=parse_number)
                except (ValueError, RecursionError):
                    pass
            response.append(text)
        elif isinstance(content, types.ImageContent):
            image_data = f"data:{content.mimeType};base64,{content.data}"
            response.append(image_data)
        elif isinstance(content, types.AudioContent):
            audio_data = f"data:{content.mimeType};base64,{content.data}"
            response.append(audio_data)
        elif isinstance(content, types.ResourceLink):
            response.append(str(content.uri))
        elif isinstance(content, types.EmbeddedResource):
            resource = content.resource
            if isinstance(resource, types.TextResourceContents):
                response.append(resource.text)
            else:
                mime_type = resource.mimeType or "application/octet-stream"
                response.append(f"data:{mime_type};base64,{resource.blob}")
    return response


def count_json_values(text: bytes) -> int:
    """Count the values in JSON, as they take far more memory than their few bytes."""
    text = text.replace(b"\\\\", b"").replace(b'\\"', b"")
    value_count = text.count(b'"') // 2
    if value_count > MAX_RESULT_VALUES:
        return value_count
    value_count = 0
    is_string = False
    for start in range(0, len(text), 1_000_000):
        parts = text[start : start + 1_000_000].split(b'"')
        outside_strings = b"".join(parts[1 if is_string else 0 :: 2])
        value_count += sum(outside_strings.count(mark) for mark in (b"{", b"[", b":", b","))
        is_string ^= len(parts) % 2 == 0
    return value_count


class ToolModel(BaseModel):
    """Counts the properties mcpo fills in, as a few bytes could take all memory."""

    def model_post_init(self, context: Any) -> None:
        if context:
            context["property_count"] += type(self).__property_count__
            if context["property_count"] > MAX_ARGUMENT_PROPERTIES:
                message = "The arguments have too many objects with too many properties, also counting unset ones"
                raise HTTPException(status_code=413, detail={"message": message})

    @classmethod
    def __pydantic_init_subclass__(cls, **options: Any) -> None:
        defaults = [None if field.is_required() else field.default for field in cls.model_fields.values()]
        cls.__property_count__ = 10 + sum(1 + len(json.dumps(default)) // 50 for default in defaults)


def name_needs_alias(name: str) -> bool:
    """Check if a field name needs aliasing (if it starts with '_' or 'model_')."""
    return name.startswith(("_", "model_"))


def generate_alias_name(original_name: str, existing_names: set) -> str:
    """
    Generate an alias field name by stripping unwanted chars, and avoiding conflicts with existing names.

    Args:
        original_name: The original field name (should start with '_' or 'model_')
        existing_names: Set of existing names to avoid conflicts with

    Returns:
        An alias name that doesn't conflict with existing names
    """
    alias_name = original_name.lstrip("_")
    # Handle potential naming conflicts
    original_alias_name = alias_name
    suffix_counter = 1
    while alias_name in existing_names:
        alias_name = f"{original_alias_name}_{suffix_counter}"
        suffix_counter += 1
    return alias_name


def _with_schema_constraints(type_hint: Any, prop_schema: Dict[str, Any]) -> Any:
    """Show the schema's value limits in the OpenAPI spec without enforcing them."""
    constraints = {
        key: prop_schema[key] for key in SCHEMA_CONSTRAINT_KEYS if key in prop_schema
    }
    if not constraints:
        return type_hint
    return Annotated[type_hint, Field(json_schema_extra=constraints)]


def _process_schema_property(
    _model_cache: Dict[str, Type],
    prop_schema: Dict[str, Any],
    model_name_prefix: str,
    prop_name: str,
    is_required: bool,
    schema_defs: Optional[Dict] = None,
    resolving_refs: tuple[str, ...] = (),
    property_counter: Optional[Counter] = None,
) -> tuple[Union[Type, List, ForwardRef, Any], FieldInfo]:
    """
    Recursively processes a schema property to determine its Python type hint
    and Pydantic Field definition.

    Returns:
        A tuple containing (python_type_hint, pydantic_field).
        The pydantic_field contains default value and description.
    """
    if property_counter is None:
        property_counter = Counter()
    property_counter["properties"] += 1
    is_over_limit = property_counter["properties"] > MAX_SCHEMA_PROPERTIES
    while isinstance(prop_schema, dict) and "$ref" in prop_schema and not is_over_limit:
        ref = prop_schema["$ref"]
        if ref.startswith("#/properties/"):
            # Remove common prefix in pathes.
            prefix_path = model_name_prefix.split("_form_model_")[-1]
            ref_path = ref.split("#/properties/")[-1]
            # Translate $ref path to model_name_prefix style.
            ref_path = ref_path.replace("/properties/", "_model_")
            ref_path = ref_path.replace("/items", "_item")
            # If $ref path is a prefix substring of model_name_prefix path,
            # there exists a circular reference.
            # The loop should be broke with a return to avoid exception.
            if prefix_path.startswith(ref_path):
                # TODO: Find the exact type hint for the $ref.
                return Any, Field(default=None, description="")
        # "#" is the root schema, which is always being resolved
        if ref == "#" or ref in resolving_refs:
            return Any, Field(default=None, description="")
        resolving_refs += (ref,)
        prop_schema = schema_defs
        for raw_part in ref.removeprefix("#/").split("/"):
            part: Union[str, int] = raw_part.replace("~1", "/").replace("~0", "~")
            if isinstance(prop_schema, list):
                part = int(part)
            prop_schema = prop_schema[part]
        # Each use of a reference repeats its text, so long text counts as more properties
        property_counter["properties"] += len(json.dumps(prop_schema, ensure_ascii=False)) // 1_000
        is_over_limit = property_counter["properties"] > MAX_SCHEMA_PROPERTIES

    if isinstance(prop_schema, bool):
        prop_schema = {}

    prop_type = prop_schema.get("type")
    prop_desc = prop_schema.get("description", "")

    default_value = ... if is_required else prop_schema.get("default", None)
    pydantic_field = Field(default=default_value, description=prop_desc)

    if "const" in prop_schema:
        return Literal[prop_schema["const"]], pydantic_field

    if prop_schema.get("enum"):
        return Literal[tuple(prop_schema["enum"])], pydantic_field

    is_simple = prop_type in ("string", "integer", "number", "boolean")
    if is_over_limit and ("anyOf" in prop_schema or not is_simple):
        return Any, pydantic_field

    # Handle the case where prop_type is missing but 'anyOf' key exists
    # In this case, use data type from 'anyOf' to determine the type hint
    if "anyOf" in prop_schema:
        if len(prop_schema["anyOf"]) > MAX_UNION_OPTIONS:
            return Any, pydantic_field
        type_hints = []
        for i, schema_option in enumerate(prop_schema["anyOf"]):
            type_hint, _ = _process_schema_property(
                _model_cache,
                schema_option,
                f"{model_name_prefix}_{prop_name}",
                f"choice_{i}",
                False,
                schema_defs=schema_defs,
                resolving_refs=resolving_refs,
                property_counter=property_counter,
            )
            type_hints.append(type_hint)
        return Union[tuple(type_hints)], pydantic_field

    # Handle the case where prop_type is a list of types, e.g. ['string', 'number']
    if isinstance(prop_type, list):
        # Create a Union of all the types
        type_hints = []
        for type_option in prop_type:
            # Create a temporary schema with the single type and process it
            temp_schema = dict(prop_schema)
            temp_schema["type"] = type_option
            type_hint, _ = _process_schema_property(
                _model_cache,
                temp_schema,
                model_name_prefix,
                prop_name,
                False,
                schema_defs=schema_defs,
                resolving_refs=resolving_refs,
                property_counter=property_counter,
            )
            type_hints.append(type_hint)

        # Return a Union of all possible types
        return Union[tuple(type_hints)], pydantic_field

    if prop_type == "object":
        nested_properties = prop_schema.get("properties", {})
        nested_required = prop_schema.get("required", [])
        nested_fields = {}

        nested_model_name = f"{model_name_prefix}_{prop_name}_model".replace(
            "__", "_"
        ).rstrip("_")

        if nested_model_name in _model_cache:
            return _model_cache[nested_model_name], pydantic_field

        property_counter["properties"] += len(nested_model_name) // 1_000

        for name, schema in nested_properties.items():
            is_nested_required = name in nested_required
            nested_type_hint, nested_pydantic_field = _process_schema_property(
                _model_cache,
                schema,
                nested_model_name,
                name,
                is_nested_required,
                schema_defs,
                resolving_refs,
                property_counter,
            )

            if name_needs_alias(name):
                other_names = set().union(
                    nested_properties, nested_fields, _model_cache
                )
                alias_name = generate_alias_name(name, other_names)
                aliased_field = Field(
                    default=nested_pydantic_field.default,
                    description=nested_pydantic_field.description,
                    alias=name,
                )
                nested_fields[alias_name] = (nested_type_hint, aliased_field)
            else:
                nested_fields[name] = (nested_type_hint, nested_pydantic_field)

        if not nested_fields:
            return Dict[str, Any], pydantic_field

        NestedModel = create_model(nested_model_name, __base__=ToolModel, **nested_fields)
        _model_cache[nested_model_name] = NestedModel

        return NestedModel, pydantic_field

    elif prop_type == "array":
        items_schema = prop_schema.get("items")
        if not isinstance(items_schema, dict):
            # Default to list of anything if items schema is missing
            return _with_schema_constraints(List[Any], prop_schema), pydantic_field

        # Recursively determine the type of items in the array
        item_type_hint, _ = _process_schema_property(
            _model_cache,
            items_schema,
            f"{model_name_prefix}_{prop_name}",
            "item",
            False,  # Items aren't required at this level,
            schema_defs,
            resolving_refs,
            property_counter,
        )
        list_type_hint = Annotated[List[item_type_hint], FailFast()]
        return _with_schema_constraints(list_type_hint, prop_schema), pydantic_field

    elif prop_type == "string":
        return _with_schema_constraints(str, prop_schema), pydantic_field
    elif prop_type == "integer":
        return _with_schema_constraints(int, prop_schema), pydantic_field
    elif prop_type == "boolean":
        return bool, pydantic_field
    elif prop_type == "number":
        return _with_schema_constraints(float, prop_schema), pydantic_field
    elif prop_type == "null":
        return None, pydantic_field
    else:
        return Any, pydantic_field


def get_model_fields(
    form_model_name, properties, required_fields, schema_defs=None, property_counter: Optional[Counter] = None
):
    model_fields = {}

    _model_cache: Dict[str, Type] = {}
    if property_counter is None:
        property_counter = Counter()

    for param_name, param_schema in properties.items():
        is_required = param_name in required_fields
        python_type_hint, pydantic_field_info = _process_schema_property(
            _model_cache,
            param_schema,
            form_model_name,
            param_name,
            is_required,
            schema_defs,
            property_counter=property_counter,
        )

        # Handle parameter names with leading underscores (e.g., __top, __filter) which Pydantic v2 does not allow
        if name_needs_alias(param_name):
            other_names = set().union(properties, model_fields, _model_cache)
            alias_name = generate_alias_name(param_name, other_names)
            aliased_field = Field(
                default=pydantic_field_info.default,
                description=pydantic_field_info.description,
                alias=param_name,
            )
            # Use the generated type hint and Field info
            model_fields[alias_name] = (python_type_hint, aliased_field)
        else:
            model_fields[param_name] = (python_type_hint, pydantic_field_info)

    return model_fields


def dump_tool_arguments(value: Any) -> Any:
    """Dump form data, leaving out None values the request did not set."""
    if isinstance(value, BaseModel):
        return {
            field.alias or name: dump_tool_arguments(getattr(value, name))
            for name, field in type(value).model_fields.items()
            if getattr(value, name) is not None or name in value.model_fields_set
        }
    if isinstance(value, list):
        return [dump_tool_arguments(item) for item in value]
    return value


async def read_tool_arguments(form_model: Optional[Type[BaseModel]], request: Request) -> Dict[str, Any]:
    """Read the arguments of a tool call and check that they can be sent on."""
    origin = request.headers.get("origin")
    content_type = request.headers.get("content-type", "" if origin else "application/json")
    is_json = content_type.partition(";")[0].strip().lower().endswith("json")
    allowed_origins = getattr(request.app.state, "cors_allow_origins", None) or ["*"]
    # Browsers send other types to foreign websites without asking for permission
    is_foreign = (
        origin
        and "*" not in allowed_origins
        and origin not in allowed_origins
        and urlsplit(origin).netloc != request.headers.get("host")
        and request.headers.get("sec-fetch-site") != "same-origin"
    )
    message = (
        f"The arguments are larger than {MAX_MESSAGE_SIZE_MB:g} MB or have more than {MAX_MESSAGE_VALUES} values, "
        "MAX_MESSAGE_SIZE_MB raises both"
    )
    too_large = HTTPException(status_code=413, detail={"message": message})
    body = bytearray()
    if form_model:
        session_manager = getattr(request.app.state, "session_manager", None)
        size, is_busy = 0, False
        try:
            async for chunk in request.stream():
                size += len(chunk)
                if session_manager and size > 100_000:
                    is_busy = is_busy or session_manager.argument_bytes + len(chunk) > MAX_RUNNING_ARGUMENT_BYTES
                if size > MAX_MESSAGE_BYTES or is_busy:
                    body, chunk = bytearray(), b""
                body += chunk
                if session_manager:
                    session_manager.argument_bytes += len(body) - request.state.argument_bytes
                    request.state.argument_bytes = len(body)
        except ClientDisconnect:
            raise HTTPException(status_code=400, detail={"message": "The caller hung up"})
        if size > MAX_MESSAGE_BYTES:
            raise too_large
        if is_busy:
            message = "Too many large calls are running on this server, try again later"
            raise HTTPException(status_code=503, detail={"message": message})
    if is_foreign and not is_json:
        message = f"{origin} is not in --cors-allow-origins"
        raise HTTPException(status_code=403, detail={"message": message})
    if not is_json and body:
        raise HTTPException(status_code=415, detail={"message": "Content-Type must be application/json"})
    with contextlib.suppress(UnicodeError):
        body = body.decode(json.detect_encoding(body)).encode()
    if count_json_values(body) > MAX_MESSAGE_VALUES:
        raise too_large
    if not form_model:
        return {}
    try:
        form_data = form_model.model_validate(json.loads(body), context={"property_count": 0})
        arguments = dump_tool_arguments(form_data)
        # The SDK closes the connection for everyone when it can't encode a message
        to_json({"params": {"arguments": arguments}})
    except ValidationError as e:
        errors = e.errors(include_url=False, include_context=False, include_input=len(body) <= 10_000)
        detail = [
            {**error, "loc": ["body", *error["loc"]], "msg": error["msg"][:1_000]}
            for error in errors[:MAX_ARGUMENT_ERRORS]
        ]
        try:
            json.dumps(detail, allow_nan=False, ensure_ascii=False).encode()
        except ValueError:
            detail = [{key: value for key, value in error.items() if key != "input"} for error in detail]
        raise HTTPException(status_code=422, detail=detail)
    except (ValueError, RecursionError) as e:
        message = f"The body is not valid JSON: {e}" if body.strip() else "The body is empty, send at least {}"
        raise HTTPException(status_code=422, detail={"message": message})
    return arguments


def get_tool_handler(endpoint_name: str, form_model: Optional[Type[BaseModel]] = None):
    async def call_tool_with_reconnect(
        request: Request, arguments: Dict[str, Any]
    ) -> CallToolResult:
        session_manager = getattr(request.app.state, "session_manager", None)

        async def _invoke(session):
            operation = session.call_tool(endpoint_name, arguments=arguments)
            if session_manager:
                return await session_manager.run_session_operation(operation)
            return await operation

        if session_manager:
            session = session_manager.current_session
            try:
                session, _ = await session_manager.ensure_initialized()
            except ClosedResourceError:
                logger.warning(
                    "Session closed while initializing '%s'; attempting reconnect",
                    endpoint_name,
                )
                session, _ = await session_manager.reconnect(session)
            request.app.state.session = session

            try:
                return await _invoke(session)
            except (ClosedResourceError, McpError) as e:
                if isinstance(e, McpError) and not _is_session_terminated(e):
                    status = pop_http_status(e)
                    if status not in (400, 401, 403, 410, 429, 503):
                        if status:
                            # The tool may have run, so only the next call gets a new session
                            session_manager.failed_session = session
                        raise
                logger.warning(
                    "Session closed/terminated during call to '%s'; attempting reconnect",
                    endpoint_name,
                )
                session, _ = await session_manager.reconnect(session)
                request.app.state.session = session
                try:
                    return await _invoke(session)
                except McpError as e:
                    if pop_http_status(e):
                        session_manager.failed_session = session
                    raise

        session = getattr(request.app.state, "session", None)
        if not session:
            raise HTTPException(
                status_code=500,
                detail={"message": "MCP session is not available"},
            )

        return await _invoke(session)

    async def tool(request: Request):
        session_manager = getattr(request.app.state, "session_manager", None)
        request.state.argument_bytes = 0
        try:
            arguments = await read_tool_arguments(form_model, request)
            logger.info("Calling endpoint: %s", endpoint_name)
            logger.debug("Arguments for %s: %s", endpoint_name, arguments)
            result = await call_tool_with_reconnect(request, arguments)

            if result.isError:
                error_message = "Unknown tool execution error"
                if result.content and isinstance(result.content[0], types.TextContent):
                    error_message = result.content[0].text
                raise HTTPException(status_code=500, detail={"message": error_message})

            response_data = process_tool_response(result)
            return JSONResponse(
                response_data[0] if len(response_data) == 1 else response_data
            )

        except HTTPException:
            raise
        except McpError as e:
            logger.info(
                f"MCP Error calling {endpoint_name}: {traceback.format_exc()}"
            )
            status_code = MCP_ERROR_TO_HTTP_STATUS.get(e.error.code, 500)
            raise HTTPException(
                status_code=status_code,
                detail=(
                    {"message": e.error.message, "data": e.error.data}
                    if e.error.data is not None
                    else {"message": e.error.message}
                ),
            )
        except Exception as e:
            logger.info(
                f"Unexpected error calling {endpoint_name}: {traceback.format_exc()}"
            )
            raise HTTPException(
                status_code=500,
                detail={"message": "Unexpected error", "error": str(e)},
            )
        finally:
            if session_manager:
                session_manager.argument_bytes -= request.state.argument_bytes

    return tool
