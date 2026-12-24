import os
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from jose import jwt
from sqlalchemy import select
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.mcp.auth import (
    BearerAuthenticationMiddleware,
    get_authenticated_user_id,
)
from app.mcp.server import MCPSettings, create_mcp_app

pytestmark = pytest.mark.integration

_PASSWORD = "mcp-integration-password"
_MCP_SETTINGS = MCPSettings(
    host="127.0.0.1",
    port=8001,
    public_url="http://127.0.0.1:8001/mcp",
    endpoint_path="/mcp",
    allowed_hosts=("127.0.0.1:8001", "localhost:8001"),
    allowed_origins=("https://trusted.example",),
)
_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-11-25",
        "capabilities": {},
        "clientInfo": {"name": "twiggy-test-client", "version": "1.0.0"},
    },
}
_MCP_HEADERS = {
    "accept": "application/json, text/event-stream",
    "content-type": "application/json",
    "host": "127.0.0.1:8001",
}


def _signup_and_login(client) -> tuple[UUID, str]:
    email = f"m1+mcp-{uuid4().hex}@example.com"
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": email,
            "password": _PASSWORD,
            "first_name": "MCP",
            "last_name": "Tester",
            "diet_type": "veg",
            "dietary_preferences": [],
            "allergens": [],
        },
    )
    assert signup.status_code == 201
    login = client.post(
        "/api/auth/login",
        json={"email": email, "password": _PASSWORD},
    )
    assert login.status_code == 200
    return UUID(signup.json()["id"]), login.json()["token"]


def _authorization(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_mcp_app_starts_and_streamable_http_endpoint_accepts_valid_jwt(
    evaluator_integration_client,
):
    api_client, _database = evaluator_integration_client
    _user_id, token = _signup_and_login(api_client)
    app = create_mcp_app(_MCP_SETTINGS)

    with TestClient(app) as client:
        response = client.post(
            "/mcp",
            headers={**_MCP_HEADERS, **_authorization(token)},
            json=_INITIALIZE,
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "serverInfo" in response.text


def test_mcp_rejects_missing_malformed_and_expired_tokens(
    evaluator_integration_client,
):
    api_client, _database = evaluator_integration_client
    user_id, _valid_token = _signup_and_login(api_client)
    now = datetime.now(timezone.utc)
    expired_token = jwt.encode(
        {
            "sub": str(user_id),
            "iat": now - timedelta(minutes=2),
            "exp": now - timedelta(minutes=1),
            "jti": str(uuid4()),
        },
        os.environ["JWT_SECRET"],
        algorithm="HS256",
    )
    app = create_mcp_app(_MCP_SETTINGS)

    with TestClient(app) as client:
        responses = [
            client.post("/mcp", headers=_MCP_HEADERS, json=_INITIALIZE),
            client.post(
                "/mcp",
                headers={**_MCP_HEADERS, **_authorization("not-a-jwt")},
                json=_INITIALIZE,
            ),
            client.post(
                "/mcp",
                headers={**_MCP_HEADERS, **_authorization(expired_token)},
                json=_INITIALIZE,
            ),
        ]

    assert [response.status_code for response in responses] == [401, 401, 401]
    assert all(
        response.headers["www-authenticate"] == "Bearer"
        for response in responses
    )


def test_mcp_rejects_inactive_user(
    evaluator_integration_client,
    postgres_test_database,
):
    api_client, database = evaluator_integration_client
    user_id, token = _signup_and_login(api_client)
    from app.models import User

    with database.session_factory.begin() as session:
        user = session.scalar(select(User).where(User.id == user_id))
        user.is_active = False

    app = create_mcp_app(_MCP_SETTINGS)
    with TestClient(app) as client:
        response = client.post(
            "/mcp",
            headers={**_MCP_HEADERS, **_authorization(token)},
            json=_INITIALIZE,
        )

    assert response.status_code == 401


def test_authenticated_identity_is_isolated_between_requests(
    evaluator_integration_client,
):
    api_client, _database = evaluator_integration_client
    first_user_id, first_token = _signup_and_login(api_client)
    second_user_id, second_token = _signup_and_login(api_client)

    async def identify(_request):
        return JSONResponse({"user_id": str(get_authenticated_user_id())})

    app = BearerAuthenticationMiddleware(
        Starlette(routes=[Route("/whoami", identify)])
    )
    with TestClient(app) as client:
        first_response = client.get(
            "/whoami",
            headers=_authorization(first_token),
        )
        second_response = client.get(
            "/whoami",
            headers=_authorization(second_token),
        )
        missing_response = client.get("/whoami")

    assert first_response.json()["user_id"] == str(first_user_id)
    assert second_response.json()["user_id"] == str(second_user_id)
    assert missing_response.status_code == 401


def test_mcp_rejects_disallowed_host_and_origin(
    evaluator_integration_client,
):
    api_client, _database = evaluator_integration_client
    _user_id, token = _signup_and_login(api_client)
    app = create_mcp_app(_MCP_SETTINGS)

    with TestClient(app) as client:
        disallowed_host = client.post(
            "/mcp",
            headers={
                **_MCP_HEADERS,
                **_authorization(token),
                "host": "attacker.example",
            },
            json=_INITIALIZE,
        )
        disallowed_origin = client.post(
            "/mcp",
            headers={
                **_MCP_HEADERS,
                **_authorization(token),
                "origin": "https://attacker.example",
            },
            json=_INITIALIZE,
        )

    assert disallowed_host.status_code == 421
    assert disallowed_origin.status_code == 403
