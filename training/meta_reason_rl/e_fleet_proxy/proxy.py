#!/usr/bin/env python3
"""One slot of the E-FLEET proxy layer — a STREAMING hot-swappable reverse proxy.

The training run's E fleet points each endpoint slot at a STABLE loopback URL
(http://127.0.0.1:PORT/...). This proxy forwards each request to whatever URL is
in UPSTREAM_FILE (re-read PER REQUEST), so you can add / drop / swap the real E
endpoint behind a slot with NO run restart — just rewrite the file (repoint.sh).

Engine-level load balancing is now the ROUTER's job (MultiEndpointEClient does
least-connections across per-engine endpoints, pinning each with an
X-data-parallel-rank header). This proxy is pure plumbing: it forwards the
request unchanged (including the router's X-data-parallel-rank header) and hot-
swaps the upstream. It does NO balancing of its own.

Why streaming (NOT buffering): the E path uses stream=true (SSE), and the run's
e_client has a sock_read idle timeout (~240s). A buffering proxy would read the
whole upstream response before sending anything, going idle on the loopback side
during a long (>240s) generation -> the client kills it; it also defeats SSE vs
Cloudflare's ~252s buffered-response cutoff on the proxy->tunnel hop. So we pass
each chunk through as it arrives.

Slot DROP: write "BLACKHOLE" (or empty) into UPSTREAM_FILE -> the proxy returns a
fast, CONSISTENT 503, so the fleet breaker trips this slot and KEEPS it out.
(Unlike a flapping tunnel, a black-holed slot never intermittently recovers, so
it can't keep getting re-admitted — which is exactly what wedged us before.)

Env:
  PROXY_PORT         loopback port to listen on (required)
  UPSTREAM_FILE      file holding the current upstream URL or "BLACKHOLE" (required)
  PROXY_TIMEOUT_S    (default 3600) total per-request upstream timeout
  PROXY_SOCK_READ_S  (default 240)  inter-chunk idle timeout on the upstream hop
  PROXY_SOCK_CONN_S  (default 15)   connect timeout on the upstream hop
"""
from __future__ import annotations

import os

import aiohttp
from aiohttp import web

PORT = int(os.environ["PROXY_PORT"])
UPSTREAM_FILE = os.environ["UPSTREAM_FILE"]
TOTAL_S = float(os.environ.get("PROXY_TIMEOUT_S", "3600"))
SOCK_READ_S = float(os.environ.get("PROXY_SOCK_READ_S", "240"))
SOCK_CONN_S = float(os.environ.get("PROXY_SOCK_CONN_S", "15"))

# Hop-by-hop / connection headers we must NOT forward. Host is dropped so aiohttp
# sets it from the upstream URL (Cloudflare needs Host+SNI = the tunnel host);
# Content-Length is recomputed; Accept-Encoding dropped so we stream plain bytes.
# X-data-parallel-rank is deliberately NOT dropped: the router sets it to pin an
# engine, and it must reach vLLM.
_DROP = {
    "host", "content-length", "connection", "keep-alive", "transfer-encoding",
    "te", "trailer", "upgrade", "proxy-authorization", "proxy-authenticate",
    "accept-encoding",
}


def _current_upstream() -> str:
    try:
        with open(UPSTREAM_FILE) as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


async def _handle(request: web.Request) -> web.StreamResponse:
    upstream = _current_upstream()
    if not upstream or upstream.upper() == "BLACKHOLE":
        # Slot disabled/dropped: fast + CONSISTENT failure so the fleet breaker
        # trips this slot and keeps it out (no intermittent re-admission).
        return web.Response(status=503, text="e-fleet-proxy: slot disabled (BLACKHOLE)")

    body = await request.read()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _DROP}

    out: web.StreamResponse | None = None
    try:
        async with request.app["session"].request(
            request.method, upstream, data=body, headers=headers,
        ) as up:
            out = web.StreamResponse(status=up.status)
            ct = up.headers.get("Content-Type")
            if ct:
                out.headers["Content-Type"] = ct
            await out.prepare(request)  # sends status+headers; after this we can't change status
            async for chunk in up.content.iter_any():
                await out.write(chunk)
            await out.write_eof()
            return out
    except Exception as exc:  # noqa: BLE001
        if out is None or not out.prepared:
            # Failure before any bytes went out -> clean 502 (client treats as transient).
            return web.Response(status=502, text=f"e-fleet-proxy upstream error: {exc!r}")
        # Mid-stream upstream drop: response already started (200). End it truncated;
        # the run's extract_summary fails -> branch drops cleanly (block_on_failure=false).
        try:
            await out.write_eof()
        except Exception:  # noqa: BLE001
            pass
        return out


async def _health(request: web.Request) -> web.Response:
    return web.Response(text=f"ok port={PORT} upstream={_current_upstream()}\n")


async def _on_startup(app: web.Application) -> None:
    conn = aiohttp.TCPConnector(limit=512, ttl_dns_cache=10, force_close=True, enable_cleanup_closed=True)
    app["session"] = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(
            total=TOTAL_S, sock_connect=SOCK_CONN_S, sock_read=SOCK_READ_S,
        ),
        connector=conn,
    )


async def _on_cleanup(app: web.Application) -> None:
    await app["session"].close()


def main() -> None:
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    app.router.add_get("/healthz", _health)
    app.router.add_route("*", "/{tail:.*}", _handle)
    web.run_app(app, host="127.0.0.1", port=PORT, access_log=None)


if __name__ == "__main__":
    main()
