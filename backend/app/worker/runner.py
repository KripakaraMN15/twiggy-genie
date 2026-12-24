"""Standalone polling worker process: python -m app.worker.runner"""

import logging
import os
import signal
import threading
import time

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.security.tokens import create_access_token
from app.worker.config import MCPClientConfig, OpenAIConfig, WorkerConfig
from app.worker.executor import TurnExecutionService
from app.worker.fakes import FakeToolExecutor, FakeTurnProvider
from app.worker.mcp_client import RemoteMCPToolExecutor, convert_mcp_tools_to_openai_tools
from app.worker.openai_provider import OpenAITurnProvider

logger = logging.getLogger("twiggy_genie.worker")


def create_worker_session_factory() -> tuple[object, sessionmaker]:
    load_dotenv()
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured.")
    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=3,
        max_overflow=5,
    )
    return engine, sessionmaker(bind=engine, autoflush=False, autocommit=False)


def build_provider_and_executor(config: WorkerConfig):
    """Build real OpenAI + MCP adapters in production; fake only when explicitly selected."""
    if config.provider_mode == "fake":
        logger.warning("WORKER_PROVIDER_MODE=fake — using deterministic fake provider and tools.")
        return FakeTurnProvider(), FakeToolExecutor()

    openai_config = OpenAIConfig.from_environment()
    mcp_config = MCPClientConfig.from_environment()
    tool_executor = RemoteMCPToolExecutor(
        config=mcp_config,
        token_provider=None if mcp_config.auth_token else create_access_token,
    )
    discovered = tool_executor.discover_tools()
    openai_tools = convert_mcp_tools_to_openai_tools(discovered)
    provider = OpenAITurnProvider(config=openai_config, tools=openai_tools)
    return provider, tool_executor


def run_worker() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    load_dotenv()
    config = WorkerConfig.from_environment()
    provider, tool_executor = build_provider_and_executor(config)
    engine, session_factory = create_worker_session_factory()
    stop_event = threading.Event()

    def _handle_shutdown(signum, _frame) -> None:
        logger.info("Received signal %s; stopping after current step.", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    service = TurnExecutionService(
        session_factory=session_factory,
        config=config,
        provider=provider,
        tool_executor=tool_executor,
    )

    logger.info(
        "Starting Twiggy Genie worker id=%s mode=%s poll=%.2fs lease=%.1fs heartbeat=%.1fs max_attempts=%d max_iters=%d",
        config.worker_id,
        config.provider_mode,
        config.poll_interval_seconds,
        config.lease_ttl_seconds,
        config.heartbeat_interval_seconds,
        config.max_attempts,
        config.max_agent_iterations,
    )

    try:
        summary = service.recover_stale()
        logger.info("Startup recovery: %s", summary)
        last_recovery = time.monotonic()

        while not stop_event.is_set():
            now = time.monotonic()
            if now - last_recovery >= config.heartbeat_interval_seconds:
                service.recover_stale()
                last_recovery = now

            worked = service.process_next_turn()
            if not worked:
                stop_event.wait(config.poll_interval_seconds)
    finally:
        engine.dispose()
        logger.info("Worker %s shut down cleanly.", config.worker_id)


if __name__ == "__main__":
    run_worker()
