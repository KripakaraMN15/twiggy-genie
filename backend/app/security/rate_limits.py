import hashlib
import os
from functools import lru_cache

import redis
from fastapi import Depends, HTTPException, Request, status
from redis.exceptions import RedisError

_LOGIN_WINDOW_SECONDS = 15 * 60
_LOGIN_MAX_ATTEMPTS = 5
_LOGIN_KEY_PREFIX = "twiggy-genie:login:ip:"
_INCREMENT_WITH_EXPIRY = """
local attempts = redis.call('INCR', KEYS[1])
if attempts == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return attempts
"""


class LoginRateLimiter:
    def __init__(self, client: redis.Redis):
        self._client = client

    def allow(self, client_ip: str) -> bool:
        ip_digest = hashlib.sha256(client_ip.encode("utf-8")).hexdigest()
        key = f"{_LOGIN_KEY_PREFIX}{ip_digest}"
        try:
            attempts = self._client.eval(
                _INCREMENT_WITH_EXPIRY,
                1,
                key,
                _LOGIN_WINDOW_SECONDS,
            )
        except RedisError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication is temporarily unavailable.",
            ) from error

        if not isinstance(attempts, int):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication is temporarily unavailable.",
            )
        return attempts <= _LOGIN_MAX_ATTEMPTS


@lru_cache(maxsize=1)
def get_login_rate_limiter() -> LoginRateLimiter:
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is temporarily unavailable.",
        )
    try:
        client = redis.Redis.from_url(
            redis_url,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
    except (RedisError, ValueError) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is temporarily unavailable.",
        ) from error
    return LoginRateLimiter(client)


def enforce_login_rate_limit(
    request: Request,
    rate_limiter: LoginRateLimiter = Depends(get_login_rate_limiter),
) -> None:
    if request.client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is temporarily unavailable.",
        )
    if not rate_limiter.allow(request.client.host):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many login attempts. Please try again later.",
        )
