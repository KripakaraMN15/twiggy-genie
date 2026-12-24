from contextvars import ContextVar, Token
from uuid import UUID

import anyio
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app import database
from app.models import User
from app.security.tokens import InvalidTokenError, decode_access_token

_authenticated_user_id: ContextVar[UUID | None] = ContextVar(
    "mcp_authenticated_user_id",
    default=None,
)


def get_authenticated_user_id() -> UUID:
    user_id = _authenticated_user_id.get()
    if user_id is None:
        raise RuntimeError("MCP request has no authenticated user context.")
    return user_id


def _validate_user(token: str) -> UUID:
    user_id = decode_access_token(token)
    session = database.SessionLocal()
    try:
        active_user_id = session.scalar(
            select(User.id).where(
                User.id == user_id,
                User.is_active.is_(True),
            )
        )
    finally:
        session.close()

    if active_user_id is None:
        raise InvalidTokenError("Invalid access token.")
    return user_id


class BearerAuthenticationMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        authorization_headers = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"authorization"
        ]
        if len(authorization_headers) != 1:
            await self._reject(
                scope,
                receive,
                send,
                "Authentication required.",
            )
            return

        try:
            authorization = authorization_headers[0].decode("ascii")
        except UnicodeDecodeError:
            await self._reject(
                scope,
                receive,
                send,
                "Invalid or expired access token.",
            )
            return

        parts = authorization.split()
        if (
            len(parts) != 2
            or parts[0].casefold() != "bearer"
            or not parts[1]
        ):
            await self._reject(
                scope,
                receive,
                send,
                "Invalid or expired access token.",
            )
            return

        try:
            user_id = await anyio.to_thread.run_sync(_validate_user, parts[1])
        except InvalidTokenError:
            await self._reject(
                scope,
                receive,
                send,
                "Invalid or expired access token.",
            )
            return
        except SQLAlchemyError:
            await JSONResponse(
                status_code=503,
                content={"detail": "Authentication service is unavailable."},
            )(scope, receive, send)
            return

        context_token: Token[UUID | None] = _authenticated_user_id.set(user_id)
        try:
            await self.app(scope, receive, send)
        finally:
            _authenticated_user_id.reset(context_token)

    @staticmethod
    async def _reject(
        scope: Scope,
        receive: Receive,
        send: Send,
        detail: str,
    ) -> None:
        await JSONResponse(
            status_code=401,
            content={"detail": detail},
            headers={"WWW-Authenticate": "Bearer"},
        )(scope, receive, send)
