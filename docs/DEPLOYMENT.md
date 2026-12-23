# Backend deployment

## Redis for login

`POST /api/auth/login` requires a reachable Redis instance configured with
`REDIS_URL`. The login rate limiter fails closed: missing or unavailable Redis
returns a generic `503`; the application does not fall back to an in-memory
limiter. Use a secret manager for the connection URL and TLS (`rediss://`) for
production connections. See `backend/.env.example` for the variable name.

## JWT signing secret

`JWT_SECRET` must be unique to the deployment and contain at least 32 bytes.
Generate a high-entropy value, for example:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Store it in a secret manager or an ignored local `.env` file. Never use a
predictable phrase, reuse a test secret, or commit the generated value.

## Trusted proxy headers

The login limiter uses the client address in the ASGI request scope. The
application does not read `X-Forwarded-For` directly, but Uvicorn can derive
that address from forwarded headers when proxy-header handling is enabled.

When running behind a reverse proxy, trust forwarded headers only from the
proxy's explicitly configured IP addresses or narrow CIDRs. For example:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips "10.20.0.12,10.20.0.13"
```

Replace those example addresses with the actual proxy addresses. Never use
`--forwarded-allow-ips "*"` or otherwise allow arbitrary peers to supply
forwarded headers. Configure the proxy to remove client-supplied forwarding
headers and set its own trusted forwarding values, and prevent direct public
access to the application server.

If the service is not behind a trusted proxy, disable Uvicorn proxy-header
handling with `--no-proxy-headers` so the limiter uses the direct peer address.

## Delivery ETA

Order previews calculate travel time from restaurant and delivery-address
coordinates using the Haversine distance formula and an average travel speed
configured by `DELIVERY_AVERAGE_SPEED_KMPH`. It defaults to `25` km/h when the
variable is unset; set a positive finite value for the deployment. Preparation
time is the maximum `prep_minutes` among the ordered dishes. Travel time is
rounded up to whole minutes, and total ETA is preparation plus travel time.
Previews fail if either endpoint is missing coordinates.

Order status advances internally through `PLACED`, `ACCEPTED`, `PREPARING`,
`OUT_FOR_DELIVERY`, and `DELIVERED`. Customers cannot set order status through
the API. Cancellation is permitted only while an order is still `PLACED`.
Preview confirmations are single-use and expire after five minutes.

## Redis limiter integration tests

Redis integration tests are opt-in with
`TWIGGY_RUN_REDIS_INTEGRATION_TESTS=1`. Configure `TEST_REDIS_URL` to a
dedicated loopback Redis server and a non-zero logical database index, and set
`EXPECTED_TEST_REDIS_RUN_ID` to that server's Redis `run_id`. The test guard
rejects non-loopback targets, database 0, the configured application Redis
database, and a server whose run ID does not match. These tests use only
run-specific keys and delete only the key they create; they never flush a
database. Do not use production Redis or a port-forward to a remote Redis
server for this test configuration.
