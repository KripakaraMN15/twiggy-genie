from uuid import uuid4

import mcp_types as types
import pytest

from app.models.enums import ToolSideEffectClass
from app.worker.config import MCPClientConfig, WorkerConfig
from app.worker.interfaces import AmbiguousToolOutcomeError, ToolExecutionError
from app.worker.mcp_client import (
    DiscoveredTool,
    RemoteMCPToolExecutor,
    convert_mcp_tools_to_openai_tools,
    validate_tool_arguments,
)
from app.worker.runner import build_provider_and_executor


def _discovered_search() -> DiscoveredTool:
    return DiscoveredTool(
        name="search_restaurants",
        description="Search restaurants",
        input_schema={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
        side_effect_class=ToolSideEffectClass.READ_ONLY,
    )


def test_mcp_schema_conversion_filters_to_allowlist():
    tools = [
        _discovered_search(),
        DiscoveredTool(
            name="arbitrary_shell_exec",
            description="Must never be exposed",
            input_schema={"type": "object"},
            side_effect_class=ToolSideEffectClass.IRREVERSIBLE,
        ),
    ]
    openai_tools = convert_mcp_tools_to_openai_tools(tools)
    assert [t["name"] for t in openai_tools] == ["search_restaurants"]
    assert openai_tools[0]["type"] == "function"
    assert openai_tools[0]["parameters"]["required"] == ["city"]


def test_mcp_argument_validation_accepts_valid_and_rejects_invalid():
    tool = _discovered_search()
    assert validate_tool_arguments(tool, {"city": "Bengaluru"}) == {"city": "Bengaluru"}
    with pytest.raises(ToolExecutionError) as exc:
        validate_tool_arguments(tool, {"unexpected": 1})
    assert exc.value.code == "invalid_tool_arguments"


def test_mcp_executor_discover_filters_unknown_tools(monkeypatch):
    executor = RemoteMCPToolExecutor(config=MCPClientConfig())

    async def fake_list(_user_id):
        return [
            types.Tool(
                name="search_restaurants",
                description="Find places",
                input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
            ),
            types.Tool(
                name="drop_database",
                description="Dangerous",
                input_schema={"type": "object"},
            ),
        ]

    monkeypatch.setattr(executor, "_async_list_tools", fake_list)
    discovered = executor.discover_tools()
    assert [t.name for t in discovered] == ["search_restaurants"]
    assert discovered[0].side_effect_class is ToolSideEffectClass.READ_ONLY


def test_mcp_executor_executes_structured_result_and_rejects_unknown_tool(monkeypatch):
    tool = _discovered_search()
    executor = RemoteMCPToolExecutor(
        config=MCPClientConfig(),
        discovered_tools={tool.name: tool},
    )

    with pytest.raises(ToolExecutionError) as exc:
        executor.execute(tool_call_id=uuid4(), tool_name="evil_tool", arguments={})
    assert exc.value.code == "unknown_tool"

    async def fake_call(name, args, user_id):
        assert name == "search_restaurants"
        assert args == {"city": "Pune"}
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="Found 1 restaurant.")],
            structured_content={"items": [{"id": "R001"}]},
            is_error=False,
        )

    monkeypatch.setattr(executor, "_async_call_tool", fake_call)
    result = executor.execute(
        tool_call_id=uuid4(),
        tool_name="search_restaurants",
        arguments={"city": "Pune"},
    )
    assert result.result_payload == {"items": [{"id": "R001"}]}
    assert result.model_facing_payload == {"items": [{"id": "R001"}]}
    assert result.summary == "Completed search_restaurants."


def test_mcp_executor_maps_tool_error_timeout_and_malformed_response(monkeypatch):
    tool = _discovered_search()
    executor = RemoteMCPToolExecutor(
        config=MCPClientConfig(),
        discovered_tools={tool.name: tool},
    )

    async def error_call(_name, _args, _uid):
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="Bad filter")],
            is_error=True,
        )

    monkeypatch.setattr(executor, "_async_call_tool", error_call)
    with pytest.raises(ToolExecutionError) as exc:
        executor.execute(tool_call_id=uuid4(), tool_name="search_restaurants", arguments={"city": "Pune"})
    assert exc.value.code == "mcp_tool_error"

    async def timeout_call(_name, _args, _uid):
        raise TimeoutError("timed out")

    monkeypatch.setattr(executor, "_async_call_tool", timeout_call)
    with pytest.raises(AmbiguousToolOutcomeError) as exc:
        executor.execute(tool_call_id=uuid4(), tool_name="search_restaurants", arguments={"city": "Pune"})
    assert exc.value.code == "mcp_timeout"

    async def malformed_call(_name, _args, _uid):
        return "not-a-call-tool-result"

    monkeypatch.setattr(executor, "_async_call_tool", malformed_call)
    with pytest.raises(AmbiguousToolOutcomeError) as exc:
        executor.execute(tool_call_id=uuid4(), tool_name="search_restaurants", arguments={"city": "Pune"})
    assert exc.value.code == "malformed_mcp_response"


def test_runner_does_not_silently_fallback_to_fake_in_openai_mode(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    cfg = WorkerConfig(worker_id="prod-w1", provider_mode="openai")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_provider_and_executor(cfg)
