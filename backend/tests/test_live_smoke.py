"""Optional live smoke tests for real OpenAI and remote MCP servers.

Opt in explicitly with TWIGGY_RUN_LIVE_SMOKE_TESTS=1.
"""

import os
from uuid import uuid4

import pytest

from app.worker.config import MCPClientConfig, OpenAIConfig
from app.worker.interfaces import TurnContext
from app.worker.mcp_client import RemoteMCPToolExecutor
from app.worker.openai_provider import OpenAITurnProvider

pytestmark = pytest.mark.skipif(
    os.getenv("TWIGGY_RUN_LIVE_SMOKE_TESTS") != "1",
    reason="Set TWIGGY_RUN_LIVE_SMOKE_TESTS=1 to run live OpenAI/MCP smoke tests.",
)


def test_live_openai_text_turn_smoke():
    provider = OpenAITurnProvider(config=OpenAIConfig.from_environment())
    plan = provider.plan_turn(
        TurnContext(
            conversation_id=uuid4(),
            turn_id=uuid4(),
            user_id=uuid4(),
            user_message_content="Reply with the single word: ready",
        )
    )
    assert plan.assistant_text


def test_live_mcp_discovery_smoke():
    executor = RemoteMCPToolExecutor(config=MCPClientConfig.from_environment())
    tools = executor.discover_tools()
    assert len(tools) >= 1
