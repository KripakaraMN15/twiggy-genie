import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from jose import JWTError, jwt


class InvalidTokenError(ValueError):
    """Raised when a JWT is invalid or does not identify a user."""


@dataclass(frozen=True)
class JWTSettings:
    secret: str
    algorithm: str
    access_token_expire_minutes: int


def get_jwt_settings() -> JWTSettings:
    secret = os.getenv("JWT_SECRET", "")
    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError("JWT_SECRET must contain at least 32 bytes.")

    algorithm = os.getenv("JWT_ALGORITHM", "HS256")
    if algorithm != "HS256":
        raise RuntimeError("JWT_ALGORITHM must be HS256.")

    try:
        expire_minutes = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
    except ValueError as error:
        raise RuntimeError(
            "JWT_ACCESS_TOKEN_EXPIRE_MINUTES must be a positive integer."
        ) from error
    if expire_minutes <= 0:
        raise RuntimeError(
            "JWT_ACCESS_TOKEN_EXPIRE_MINUTES must be a positive integer."
        )

    return JWTSettings(
        secret=secret,
        algorithm=algorithm,
        access_token_expire_minutes=expire_minutes,
    )


def create_access_token(user_id: UUID) -> str:
    settings = get_jwt_settings()
    now = datetime.now(timezone.utc)
    claims = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=settings.access_token_expire_minutes),
        "jti": str(uuid4()),
    }
    return jwt.encode(claims, settings.secret, algorithm=settings.algorithm)


def decode_access_token(token: str) -> UUID:
    settings = get_jwt_settings()
    try:
        claims = jwt.decode(
            token,
            settings.secret,
            algorithms=[settings.algorithm],
            options={
                "require_sub": True,
                "require_exp": True,
                "require_jti": True,
            },
        )
        user_id = UUID(claims["sub"])
        UUID(claims["jti"])
    except (JWTError, KeyError, TypeError, ValueError) as error:
        raise InvalidTokenError("Invalid access token.") from error
    return user_id
