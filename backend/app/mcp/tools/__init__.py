"""MCP tool registrations."""

from mcp.server import MCPServer

from app.mcp.tools.commerce import register_tools as register_commerce_tools
from app.mcp.tools.orders import register_tools as register_order_tools


def register_tools(server: MCPServer) -> None:
    register_commerce_tools(server)
    register_order_tools(server)


__all__ = ["register_tools"]
