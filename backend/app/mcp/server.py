import os
from collections.abc import Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

import anyio
import uvicorn
from mcp_types import CallToolResult, TextContent
from mcp.server import MCPServer
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.routing import Mount

from app import database
from app.mcp.auth import BearerAuthenticationMiddleware
from app.mcp.tools import register_tools

_DEFAULT_ALLOWED_HOSTS = (
    "127.0.0.1:8001",
    "localhost:8001",
    "[::1]:8001",
)


@dataclass(frozen=True)
class MCPSettings:
    host: str
    port: int
    public_url: str
    endpoint_path: str
    allowed_hosts: tuple[str, ...]
    allowed_origins: tuple[str, ...]

    @classmethod
    def from_environment(cls) -> "MCPSettings":
        host = os.getenv("MCP_HOST", "127.0.0.1").strip()
        if not host:
            raise RuntimeError("MCP_HOST must not be empty.")

        try:
            port = int(os.getenv("MCP_PORT", "8001"))
        except ValueError as error:
            raise RuntimeError("MCP_PORT must be an integer from 1 to 65535.") from error
        if not 1 <= port <= 65535:
            raise RuntimeError("MCP_PORT must be an integer from 1 to 65535.")

        public_url = os.getenv(
            "MCP_PUBLIC_URL",
            f"http://127.0.0.1:{port}/mcp",
        ).strip()
        parsed_url = urlsplit(public_url)
        try:
            parsed_url.port
        except ValueError as error:
            raise RuntimeError("MCP_PUBLIC_URL contains an invalid port.") from error
        if (
            parsed_url.scheme not in {"http", "https"}
            or parsed_url.hostname is None
            or not parsed_url.path.startswith("/")
            or parsed_url.username is not None
            or parsed_url.password is not None
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise RuntimeError(
                "MCP_PUBLIC_URL must be an HTTP(S) endpoint URL without credentials, "
                "query, or fragment."
            )

        endpoint_path = parsed_url.path or "/mcp"
        allowed_hosts = _parse_csv(
            "MCP_ALLOWED_HOSTS",
            ",".join(_DEFAULT_ALLOWED_HOSTS),
        )
        if not allowed_hosts or any("*" in value for value in allowed_hosts):
            raise RuntimeError(
                "MCP_ALLOWED_HOSTS must contain explicit host names; wildcards are not allowed."
            )

        allowed_origins = _parse_csv("MCP_ALLOWED_ORIGINS", "")
        if any(not _is_explicit_origin(value) for value in allowed_origins):
            raise RuntimeError(
                "MCP_ALLOWED_ORIGINS must contain explicit HTTP(S) origins."
            )

        return cls(
            host=host,
            port=port,
            public_url=public_url,
            endpoint_path=endpoint_path,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        )


def _parse_csv(name: str, default: str) -> tuple[str, ...]:
    values = os.getenv(name, default)
    return tuple(value.strip() for value in values.split(",") if value.strip())


def _is_explicit_origin(origin: str) -> bool:
    parsed = urlsplit(origin)
    return (
        parsed.scheme in {"http", "https"}
        and parsed.hostname is not None
        and "*" not in parsed.hostname
        and parsed.username is None
        and parsed.password is None
        and parsed.path in {"", "/"}
        and not parsed.query
        and not parsed.fragment
    )


def create_mcp_server() -> MCPServer:
    server = MCPServer("Twiggy Genie")
    register_tools(server)
    server.middleware.append(_strict_tool_argument_middleware(server))
    return server


def _strict_tool_argument_middleware(
    server: MCPServer,
) -> Callable[
    [ServerRequestContext[Any, Any], CallNext],
    Awaitable[HandlerResult],
]:
    declared_arguments: dict[str, frozenset[str]] | None = None

    async def validate_tool_arguments(
        context: ServerRequestContext[Any, Any],
        call_next: CallNext,
    ) -> HandlerResult:
        nonlocal declared_arguments

        if context.method == "tools/list":
            result = await call_next(context)
            if isinstance(result, dict):
                for tool in result.get("tools", []):
                    if isinstance(tool, dict) and isinstance(
                        tool.get("inputSchema"), dict
                    ):
                        tool["inputSchema"]["additionalProperties"] = False
            return result

        if context.method != "tools/call":
            return await call_next(context)

        params = context.params or {}
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(tool_name, str) or not isinstance(arguments, Mapping):
            return await call_next(context)

        if declared_arguments is None:
            tools = await server.list_tools()
            declared_arguments = {
                tool.name: frozenset(tool.input_schema.get("properties", {}))
                for tool in tools
            }

        allowed_arguments = declared_arguments.get(tool_name)
        if allowed_arguments is not None and set(arguments) - allowed_arguments:
            return CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text=(
                            "Unexpected tool argument(s); use only fields listed "
                            "in the tool input schema."
                        ),
                    )
                ],
                is_error=True,
            )

        return await call_next(context)

    return validate_tool_arguments


def create_mcp_app(settings: MCPSettings | None = None) -> Starlette:
    configuration = settings or MCPSettings.from_environment()
    server = create_mcp_server()
    transport_security = TransportSecuritySettings(
        allowed_hosts=list(configuration.allowed_hosts),
        allowed_origins=list(configuration.allowed_origins),
    )
    streamable_http_app = server.streamable_http_app(
        streamable_http_path=configuration.endpoint_path,
        host=configuration.host,
        transport_security=transport_security,
    )
    authenticated_app = BearerAuthenticationMiddleware(streamable_http_app)
    cors_app = CORSMiddleware(
        authenticated_app,
        allow_origins=list(configuration.allowed_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=[
            "Accept",
            "Authorization",
            "Content-Type",
            "Last-Event-ID",
            "Mcp-Protocol-Version",
            "Mcp-Session-Id",
        ],
        expose_headers=["Mcp-Protocol-Version", "Mcp-Session-Id"],
    )

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            async with server.session_manager.run():
                yield
        finally:
            await anyio.to_thread.run_sync(database.engine.dispose)

    return Starlette(
        routes=[Mount("/", app=cors_app)],
        lifespan=lifespan,
    )


settings = MCPSettings.from_environment()
app = create_mcp_app(settings)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
    )
