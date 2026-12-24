"""Validated configuration for the durable conversation-turn worker."""

import math
import os
import socket
from dataclasses import dataclass

DEFAULT_POLL_INTERVAL_SECONDS = 0.5
DEFAULT_LEASE_TTL_SECONDS = 30.0
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 10.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_MAX_AGENT_ITERATIONS = 6
DEFAULT_OPENAI_TIMEOUT_SECONDS = 30.0
DEFAULT_MCP_SERVER_URL = "http://127.0.0.1:8001/mcp"
DEFAULT_MCP_TIMEOUT_SECONDS = 15.0
VALID_PROVIDER_MODES = frozenset({"openai", "fake"})


def _default_worker_id() -> str:
    hostname = socket.gethostname() or "worker"
    return f"{hostname}-{os.getpid()}"[:128]


def _parse_positive_float(name: str, raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as error:
        raise ValueError(f"{name} must be a positive finite number.") from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return value


def _parse_positive_int(name: str, raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


@dataclass(frozen=True)
class WorkerConfig:
    worker_id: str
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    lease_ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    max_agent_iterations: int = DEFAULT_MAX_AGENT_ITERATIONS
    provider_mode: str = "fake"

    def __post_init__(self) -> None:
        cleaned_id = self.worker_id.strip()
        if not cleaned_id or len(cleaned_id) > 128:
            raise ValueError("WORKER_ID must be between 1 and 128 characters.")
        if not math.isfinite(self.poll_interval_seconds) or self.poll_interval_seconds <= 0:
            raise ValueError("WORKER_POLL_INTERVAL_SECONDS must be a positive finite number.")
        if not math.isfinite(self.lease_ttl_seconds) or self.lease_ttl_seconds <= 0:
            raise ValueError("WORKER_LEASE_TTL_SECONDS must be a positive finite number.")
        if (
            not math.isfinite(self.heartbeat_interval_seconds)
            or self.heartbeat_interval_seconds <= 0
        ):
            raise ValueError("WORKER_HEARTBEAT_INTERVAL_SECONDS must be a positive finite number.")
        if self.heartbeat_interval_seconds >= self.lease_ttl_seconds:
            raise ValueError(
                "WORKER_HEARTBEAT_INTERVAL_SECONDS must be shorter than WORKER_LEASE_TTL_SECONDS."
            )
        if self.max_attempts <= 0:
            raise ValueError("WORKER_MAX_ATTEMPTS must be a positive integer.")
        if self.max_agent_iterations <= 0:
            raise ValueError("WORKER_MAX_AGENT_ITERATIONS must be a positive integer.")
        if self.provider_mode not in VALID_PROVIDER_MODES:
            raise ValueError("WORKER_PROVIDER_MODE must be 'openai' or 'fake'.")

    @classmethod
    def from_environment(cls) -> "WorkerConfig":
        raw_worker_id = os.getenv("WORKER_ID", "").strip()
        worker_id = raw_worker_id if raw_worker_id else _default_worker_id()
        provider_mode = os.getenv("WORKER_PROVIDER_MODE", "openai").strip().lower()
        return cls(
            worker_id=worker_id,
            poll_interval_seconds=_parse_positive_float(
                "WORKER_POLL_INTERVAL_SECONDS",
                os.getenv("WORKER_POLL_INTERVAL_SECONDS"),
                DEFAULT_POLL_INTERVAL_SECONDS,
            ),
            lease_ttl_seconds=_parse_positive_float(
                "WORKER_LEASE_TTL_SECONDS",
                os.getenv("WORKER_LEASE_TTL_SECONDS"),
                DEFAULT_LEASE_TTL_SECONDS,
            ),
            heartbeat_interval_seconds=_parse_positive_float(
                "WORKER_HEARTBEAT_INTERVAL_SECONDS",
                os.getenv("WORKER_HEARTBEAT_INTERVAL_SECONDS"),
                DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
            ),
            max_attempts=_parse_positive_int(
                "WORKER_MAX_ATTEMPTS",
                os.getenv("WORKER_MAX_ATTEMPTS"),
                DEFAULT_MAX_ATTEMPTS,
            ),
            max_agent_iterations=_parse_positive_int(
                "WORKER_MAX_AGENT_ITERATIONS",
                os.getenv("WORKER_MAX_AGENT_ITERATIONS"),
                DEFAULT_MAX_AGENT_ITERATIONS,
            ),
            provider_mode=provider_mode,
        )


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str
    model: str
    timeout_seconds: float = DEFAULT_OPENAI_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not self.api_key or not self.api_key.strip():
            raise ValueError("OPENAI_API_KEY is required when WORKER_PROVIDER_MODE=openai.")
        if not self.model or not self.model.strip():
            raise ValueError("OPENAI_MODEL is required when WORKER_PROVIDER_MODE=openai.")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("OPENAI_TIMEOUT_SECONDS must be a positive finite number.")

    @classmethod
    def from_environment(cls) -> "OpenAIConfig":
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            model=os.getenv("OPENAI_MODEL", "").strip(),
            timeout_seconds=_parse_positive_float(
                "OPENAI_TIMEOUT_SECONDS",
                os.getenv("OPENAI_TIMEOUT_SECONDS"),
                DEFAULT_OPENAI_TIMEOUT_SECONDS,
            ),
        )


@dataclass(frozen=True)
class MCPClientConfig:
    server_url: str = DEFAULT_MCP_SERVER_URL
    timeout_seconds: float = DEFAULT_MCP_TIMEOUT_SECONDS
    auth_token: str | None = None

    def __post_init__(self) -> None:
        url = self.server_url.strip()
        if not (url.startswith("http://") or url.startswith("https://")):
            raise ValueError("MCP_SERVER_URL must be an HTTP(S) URL.")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("MCP_TIMEOUT_SECONDS must be a positive finite number.")

    @classmethod
    def from_environment(cls) -> "MCPClientConfig":
        raw_url = os.getenv("MCP_SERVER_URL") or os.getenv("MCP_PUBLIC_URL") or DEFAULT_MCP_SERVER_URL
        raw_token = os.getenv("MCP_AUTH_TOKEN", "").strip()
        return cls(
            server_url=raw_url.strip(),
            timeout_seconds=_parse_positive_float(
                "MCP_TIMEOUT_SECONDS",
                os.getenv("MCP_TIMEOUT_SECONDS"),
                DEFAULT_MCP_TIMEOUT_SECONDS,
            ),
            auth_token=raw_token or None,
        )
