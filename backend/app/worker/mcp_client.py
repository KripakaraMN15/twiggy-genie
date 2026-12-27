"""Remote MCP Streamable HTTP client, schema bridge, and argument validation (M4.4)."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import anyio
import jsonschema
import mcp_types as types
from mcp.client.session import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from app.models.enums import ToolSideEffectClass
from app.worker.untrusted_data import (
    MAX_RAW_MODEL_TOOL_RESULT_BYTES,
    _check_raw_payload_size,
    safe_model_tool_result,
)
from app.worker.config import MCPClientConfig
from app.worker.interfaces import (
    AmbiguousToolOutcomeError,
    TOOL_SIDE_EFFECT_CLASSES,
    ToolExecutionError,
    ToolExecutionResult,
    classify_tool_side_effect,
    sanitize_error_detail,
)

# Explicit allowlist of MCP tools that may be exposed to the model and invoked.
ALLOWED_MCP_TOOLS: frozenset[str] = frozenset(TOOL_SIDE_EFFECT_CLASSES.keys())


@dataclass(frozen=True)
class DiscoveredTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    side_effect_class: ToolSideEffectClass


def convert_mcp_tools_to_openai_tools(
    tools: Sequence[DiscoveredTool],
) -> list[dict[str, Any]]:
    """Convert allowed discovered MCP tools to OpenAI Responses API function-tool schemas."""
    result: list[dict[str, Any]] = []
    for tool in tools:
        if tool.name not in ALLOWED_MCP_TOOLS:
            continue
        parameters = dict(tool.input_schema) if isinstance(tool.input_schema, Mapping) else {"type": "object", "properties": {}}
        parameters.setdefault("type", "object")
        result.append(
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description or f"Invoke {tool.name}.",
                "parameters": parameters,
            }
        )
    return result


def validate_tool_arguments(
    tool: DiscoveredTool,
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate model-generated arguments against the discovered MCP JSON input schema."""
    if not isinstance(arguments, Mapping):
        raise ToolExecutionError("invalid_tool_arguments", "Tool arguments must be a JSON object.")
    payload = dict(arguments)
    schema = tool.input_schema
    if isinstance(schema, Mapping):
        try:
            jsonschema.validate(instance=payload, schema=dict(schema))
        except jsonschema.ValidationError as error:
            raise ToolExecutionError(
                "invalid_tool_arguments",
                sanitize_error_detail(error.message, "Tool arguments failed schema validation."),
            ) from None
    return payload


def _parse_call_tool_result(
    tool_name: str,
    raw_result: Any,
) -> ToolExecutionResult:
    """Validate and normalize an MCP CallToolResult into ToolExecutionResult."""
    if not isinstance(raw_result, types.CallToolResult):
        raise AmbiguousToolOutcomeError(
            "malformed_mcp_response",
            "MCP server returned an unexpected response type.",
        )

    text_parts: list[str] = []
    text_bytes = 0
    for item in raw_result.content or ():
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            encoded_size = len(text.encode("utf-8", errors="replace"))
            if text_bytes + encoded_size > MAX_RAW_MODEL_TOOL_RESULT_BYTES:
                raise AmbiguousToolOutcomeError(
                    "malformed_mcp_response",
                    "MCP server returned an oversized response.",
                )
            text_parts.append(text.strip())
            text_bytes += encoded_size
    joined_text = " ".join(text_parts)

    if raw_result.is_error:
        raise ToolExecutionError(
            "mcp_tool_error",
            "The requested tool could not complete safely.",
        )

    structured = raw_result.structured_content
    if isinstance(structured, Mapping):
        try:
            _check_raw_payload_size(structured, allow_top_catalog_page=tool_name in {"search_restaurants", "get_menu"})
        except ValueError:
            raise AmbiguousToolOutcomeError(
                "malformed_mcp_response",
                "MCP server returned an oversized or malformed structured response.",
            ) from None
        result_payload = dict(structured)
    elif joined_text:
        try:
            parsed = json.loads(joined_text)
        except json.JSONDecodeError:
            parsed = {"text": joined_text}
        result_payload = parsed if isinstance(parsed, dict) else {"value": parsed}
    else:
        raise AmbiguousToolOutcomeError(
            "malformed_mcp_response",
            f"Tool {tool_name} returned an empty response.",
        )

    model_payload = None
    if tool_name in {
        "search_restaurants", "get_menu", "add_to_cart", "view_cart",
        "preview_order", "place_order", "track_order", "cancel_order",
    }:
        model_payload = safe_model_tool_result(tool_name, result_payload)
    # MCP text content is externally supplied even when structured content is
    # present. Never persist it into TOOL_RESULT events or downstream SSE.
    summary = f"Completed {tool_name}." if model_payload is not None else (
        f"Completed {tool_name}; result could not be safely represented."
    )
    return ToolExecutionResult(
        summary=summary,
        result_payload=result_payload,
        model_facing_payload=model_payload,
    )


class RemoteMCPToolExecutor:
    """Production MCP tool executor using Streamable HTTP transport (mcp 2.x SDK)."""

    def __init__(
        self,
        *,
        config: MCPClientConfig,
        allowed_tools: frozenset[str] = ALLOWED_MCP_TOOLS,
        token_provider: Callable[[UUID], str] | None = None,
        discovered_tools: Mapping[str, DiscoveredTool] | None = None,
    ) -> None:
        self._config = config
        self._allowed_tools = allowed_tools
        self._token_provider = token_provider
        self._discovered_tools: dict[str, DiscoveredTool] = (
            dict(discovered_tools) if discovered_tools is not None else {}
        )

    def _build_headers(self, user_id: UUID | None = None) -> dict[str, str]:
        token = self._config.auth_token
        if user_id is not None and self._token_provider is not None:
            token = self._token_provider(user_id)
        if not token:
            return {}
        return {"Authorization": f"Bearer {token}"}

    def discover_tools(self, *, user_id: UUID | None = None) -> list[DiscoveredTool]:
        """Connect to the remote MCP server, list tools, and cache allowed definitions."""
        raw_tools = anyio.run(self._async_list_tools, user_id)
        discovered: dict[str, DiscoveredTool] = {}
        for tool in raw_tools:
            if tool.name not in self._allowed_tools:
                continue
            schema = dict(tool.input_schema) if isinstance(tool.input_schema, Mapping) else {}
            discovered[tool.name] = DiscoveredTool(
                name=tool.name,
                description=tool.description or "",
                input_schema=schema,
                side_effect_class=classify_tool_side_effect(tool.name),
            )
        self._discovered_tools = discovered
        return list(discovered.values())

    def get_discovered_tools(self) -> list[DiscoveredTool]:
        return list(self._discovered_tools.values())

    def execute(
        self,
        *,
        tool_call_id: UUID,
        tool_name: str,
        arguments: Mapping[str, Any],
        user_id: UUID | None = None,
    ) -> ToolExecutionResult:
        """Validate allowlist & arguments, then execute one MCP tool call over Streamable HTTP."""
        del tool_call_id  # Tracked in conversation_tool_calls ledger by caller.
        if tool_name not in self._allowed_tools:
            raise ToolExecutionError(
                "unknown_tool",
                f"Tool '{tool_name}' is not allowed.",
            )
        tool = self._discovered_tools.get(tool_name)
        if tool is None:
            raise ToolExecutionError(
                "unknown_tool",
                f"Tool '{tool_name}' has not been discovered from the MCP server.",
            )
        validated_args = validate_tool_arguments(tool, arguments)

        try:
            raw_result = anyio.run(
                self._async_call_tool,
                tool_name,
                validated_args,
                user_id,
            )
        except (TimeoutError, ConnectionError, OSError):
            raise AmbiguousToolOutcomeError(
                "mcp_timeout",
                f"Connection to MCP server failed while executing {tool_name}.",
            ) from None
        except (ToolExecutionError, AmbiguousToolOutcomeError):
            raise
        except Exception:
            raise AmbiguousToolOutcomeError(
                "mcp_transport_error",
                f"MCP transport error occurred while executing {tool_name}.",
            ) from None

        return _parse_call_tool_result(tool_name, raw_result)

    async def _async_list_tools(self, user_id: UUID | None) -> list[types.Tool]:
        headers = self._build_headers(user_id)
        async with create_mcp_http_client(
            headers=headers or None,
            timeout=self._config.timeout_seconds,
        ) as http_client:
            async with streamable_http_client(
                self._config.server_url,
                http_client=http_client,
            ) as (read_stream, write_stream, *_):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    response = await session.list_tools()
                    return list(response.tools)

    async def _async_call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        user_id: UUID | None,
    ) -> Any:
        headers = self._build_headers(user_id)
        async with create_mcp_http_client(
            headers=headers or None,
            timeout=self._config.timeout_seconds,
        ) as http_client:
            async with streamable_http_client(
                self._config.server_url,
                http_client=http_client,
            ) as (read_stream, write_stream, *_):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await session.call_tool(
                        tool_name,
                        arguments,
                        read_timeout_seconds=self._config.timeout_seconds,
                    )
