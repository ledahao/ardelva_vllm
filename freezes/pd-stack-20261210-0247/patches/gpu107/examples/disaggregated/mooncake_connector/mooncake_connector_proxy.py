# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import asyncio
import ipaddress
import itertools
import json
import os
import re
import urllib
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response


def maybe_wrap_ipv6_address(address: str) -> str:
    try:
        ipaddress.IPv6Address(address)
        return f"[{address}]"
    except ValueError:
        return address


def make_http_path(host: str, port: int) -> str:
    return f"http://{host}:{port}"


def prefiller_cycle(prefill_clients: list[Any]):
    while True:
        for prefill_client in prefill_clients:
            for i in range(prefill_client["dp_size"]):
                yield prefill_client, i


async def get_prefiller_info(prefill_clients: list, ready: asyncio.Event):
    for prefill_client in prefill_clients:
        while True:
            try:
                # Wait for prefill service to be ready
                response = await prefill_client["client"].get("/health")
                response.raise_for_status()
            except Exception:
                await asyncio.sleep(1)
                continue

            response = await prefill_client["client"].get(
                prefill_client["bootstrap_addr"] + "/query"
            )
            response.raise_for_status()
            data = response.json()
            break

        for dp_rank, dp_entry in data.items():
            prefill_client["dp_engine_id"][int(dp_rank)] = dp_entry["engine_id"]
        dp_size = len(data)
        prefill_client["dp_size"] = dp_size
        print(f"Inited prefiller {prefill_client['url']} with dp_size={dp_size}")

    ready.set()
    print("All prefiller instances are ready.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager to handle startup and shutdown events."""
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.ready = asyncio.Event()

    # Create prefill clients
    for i, (url, bootstrap_port) in enumerate(global_args.prefill):
        parsed_url = urllib.parse.urlparse(url)
        hostname = maybe_wrap_ipv6_address(parsed_url.hostname)
        app.state.prefill_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=url,
                    limits=httpx.Limits(
                        max_connections=None,
                        max_keepalive_connections=None,
                    ),
                ),
                "url": url,
                "bootstrap_addr": make_http_path(hostname, bootstrap_port or 8998),
                "dp_engine_id": {},
            }
        )

    # Create decode clients
    for i, url in enumerate(global_args.decode):
        parsed_url = urllib.parse.urlparse(url)
        hostname = maybe_wrap_ipv6_address(parsed_url.hostname)
        app.state.decode_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=url,
                    limits=httpx.Limits(
                        max_connections=None,
                        max_keepalive_connections=None,
                    ),
                ),
            }
        )

    asyncio.create_task(get_prefiller_info(app.state.prefill_clients, app.state.ready))

    # Initialize round-robin iterators
    app.state.prefill_iterator = prefiller_cycle(app.state.prefill_clients)
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))

    print(
        f"Got {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients."
    )

    yield

    # Shutdown: Close all clients
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()

    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


# Update FastAPI app initialization to use lifespan
app = FastAPI(lifespan=lifespan)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8000)
    # Always use 127.0.0.1 as localhost binds to IPv6 which is blocked on CI
    parser.add_argument("--host", type=str, default="127.0.0.1")

    # For prefiller instances
    parser.add_argument(
        "--prefill",
        nargs="+",
        action="append",
        dest="prefill_raw",
        metavar=("URL", "bootstrap_port"),
        help=(
            "Prefill server URL and optional bootstrap port. "
            "Can be specified multiple times. "
            "Format: --prefill URL [BOOTSTRAP_PORT]. "
            "BOOTSTRAP_PORT can be a port number, "
            "'none', or omitted (defaults to none)."
        ),
    )

    # For decoder instances
    parser.add_argument(
        "--decode",
        nargs=1,
        action="append",
        dest="decode_raw",
        metavar=("URL",),
        help="Decode server URL. Can be specified multiple times.",
    )

    args = parser.parse_args()
    args.prefill = _parse_prefill_urls(args.prefill_raw)
    args.decode = _parse_decode_urls(args.decode_raw)

    return args


# From sglang router_args.py
def _parse_prefill_urls(prefill_list):
    """Parse prefill URLs from --prefill arguments.

    Format: --prefill URL [BOOTSTRAP_PORT]

    Example:
        --prefill http://prefill1:8080 9000  # With bootstrap port
        --prefill http://prefill2:8080 none  # Explicitly no bootstrap port
        --prefill http://prefill3:8080       # Defaults to no bootstrap port

    """
    if not prefill_list:
        return []

    prefill_urls = []
    for prefill_args in prefill_list:
        url = prefill_args[0]

        # Handle optional bootstrap port
        if len(prefill_args) >= 2:
            bootstrap_port_str = prefill_args[1]
            # Handle 'none' as None
            if bootstrap_port_str.lower() == "none":
                bootstrap_port = None
            else:
                try:
                    bootstrap_port = int(bootstrap_port_str)
                except ValueError as e:
                    raise ValueError(
                        f"Invalid bootstrap port: {bootstrap_port_str}. Must be a number or 'none'"  # noqa: E501
                    ) from e
        else:
            # No bootstrap port specified, default to None
            bootstrap_port = None

        prefill_urls.append((url, bootstrap_port))

    return prefill_urls


def _parse_decode_urls(decode_list):
    """Parse decode URLs from --decode arguments.

    Format: --decode URL
    Example: --decode http://decode1:8081 --decode http://decode2:8081
    """
    if not decode_list:
        return []

    # decode_list is a list of single-element lists due to nargs=1
    return [url[0] for url in decode_list]


def get_next_client(app, service_type: str):
    """Get the next client in round-robin fashion.

    Args:
        app: The FastAPI app instance
        service_type: Either 'prefill' or 'decode'

    Returns:
        The next client to use

    """
    if service_type == "prefill":
        return next(app.state.prefill_iterator)
    elif service_type == "decode":
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    else:
        raise ValueError(f"Unknown service type: {service_type}")


def log_lifecycle(request_id, side, event, **fields):
    if os.environ.get("MOONCAKE_BRIEF28_PROBE") == "1":
        print(
            "mooncake_proxy "
            + json.dumps(
                dict(
                    request_id=request_id,
                    transfer_id=f"xfer-{request_id}",
                    side=side,
                    event=event,
                    monotonic=asyncio.get_running_loop().time(),
                    **fields,
                )
            ),
            flush=True,
        )


def connection_trace(request_id, side):
    async def trace(event, _info):
        if event.startswith(("connection.connect_tcp.", "connection.start_tls.")):
            log_lifecycle(request_id, side, event)

    return {"trace": trace} if os.environ.get("MOONCAKE_BRIEF28_PROBE") == "1" else {}


async def send_request_to_service(
    client_info: dict, dp_rank: int, endpoint: str, req_data: dict, request_id: str
):
    """Send a request to a service using a client from the pool."""
    req_data = req_data.copy()
    req_data["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "cache_only": True,
        "transfer_id": f"xfer-{request_id}",
    }
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        "X-data-parallel-rank": str(dp_rank),
    }

    probe = os.environ.get("MOONCAKE_BRIEF28_PROBE") == "1"
    if probe:
        started = asyncio.get_running_loop().time()
        engine_id = client_info["dp_engine_id"].get(dp_rank)
        print(
            f"brief28 p_submit transfer_id=xfer-{request_id} "
            f"dp={dp_rank} engine_id={engine_id}",
            flush=True,
        )
    log_lifecycle(request_id, "prefill", "submit")
    try:
        async with client_info["client"].stream(
            "POST",
            endpoint,
            json=req_data,
            headers=headers,
            extensions=connection_trace(request_id, "prefill"),
        ) as response:
            log_lifecycle(request_id, "prefill", "headers", status=response.status_code)
            response.raise_for_status()
            body = await response.aread()
            if body and "json" in response.headers.get("content-type", ""):
                payload = response.json()
                if isinstance(payload, dict) and (
                    payload.get("error") or payload.get("object") == "error"
                ):
                    raise ValueError("Prefill returned an error envelope")
    except (Exception, asyncio.CancelledError) as exc:
        log_lifecycle(request_id, "prefill", "failed", exception=type(exc).__name__)
        if probe:
            elapsed = asyncio.get_running_loop().time() - started
            print(
                f"brief28 p_http transfer_id=xfer-{request_id} "
                f"dp={dp_rank} engine_id={engine_id} "
                f"exception={type(exc).__name__} elapsed={elapsed:.3f}",
                flush=True,
            )
        raise
    log_lifecycle(request_id, "prefill", "complete")
    if probe:
        elapsed = asyncio.get_running_loop().time() - started
        print(
            f"brief28 p_http transfer_id=xfer-{request_id} "
            f"dp={dp_rank} engine_id={engine_id} "
            f"status={response.status_code} elapsed={elapsed:.3f}",
            flush=True,
        )


def is_error_event(data):
    if '"error"' not in data:
        return False
    try:
        payload = json.loads(data)
    except ValueError:
        return False
    return isinstance(payload, dict) and (
        bool(payload.get("error"))
        or payload.get("object") == "error"
        or payload.get("type") == "error"
    )


async def read_decode(client, endpoint, payload, request_id, frames):
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }
    terminal = b""
    terminal_kind = "complete"
    log_lifecycle(request_id, "decode", "submit")
    try:
        async with client.stream(
            "POST",
            endpoint,
            json=payload,
            headers=headers,
            extensions=connection_trace(request_id, "decode"),
        ) as response:
            log_lifecycle(request_id, "decode", "headers", status=response.status_code)
            response.raise_for_status()
            if not payload.get("stream"):
                terminal = await response.aread()
            else:
                lines = []
                async for line in response.aiter_lines():
                    if line:
                        lines.append(line)
                        continue
                    if not lines:
                        continue
                    frame = ("\n".join(lines) + "\n\n").encode()
                    data = "\n".join(
                        item[5:].removeprefix(" ")
                        for item in lines
                        if item.startswith("data:")
                    )
                    lines.clear()
                    # Keep [DONE] until both upstreams have completed. Continue
                    # reading to release the HTTP connection on the healthy path.
                    if data.strip() == "[DONE]":
                        terminal = frame
                    elif not terminal:
                        if is_error_event(data):
                            log_lifecycle(request_id, "decode", "error_event")
                            terminal = frame
                            terminal_kind = "upstream_error"
                            break
                        await frames.put((frame, "frame"))
        await frames.put((terminal, terminal_kind))
        log_lifecycle(request_id, "decode", "complete")
    except asyncio.CancelledError:
        log_lifecycle(request_id, "decode", "cancelled")
        raise
    except Exception as exc:  # noqa: BLE001 - Relay all producer errors to the response.
        log_lifecycle(request_id, "decode", "failed", exception=type(exc).__name__)
        await frames.put((b"", "decode_failed"))


class CoordinatedResponse(Response):
    def __init__(self, prefill, decode, endpoint, payload, headers):
        self.prefill = prefill
        self.decode = decode
        self.endpoint = endpoint
        self.payload = payload
        self.correlation = headers
        super().__init__(
            headers=headers,
            media_type="text/event-stream"
            if payload.get("stream")
            else "application/json",
        )
        del self.headers["content-length"]

    async def __call__(self, scope, receive, send):
        async def wait_disconnect():
            while (await receive())["type"] != "http.disconnect":
                pass

        serve = asyncio.create_task(self.serve(scope, receive, send))
        disconnect = asyncio.create_task(wait_disconnect())
        try:
            await asyncio.wait((serve, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if serve.done():
                serve.result()
            elif disconnect.done():
                disconnect.result()
        finally:
            serve.cancel()
            disconnect.cancel()
            await asyncio.gather(serve, disconnect, return_exceptions=True)

    async def serve(self, scope, receive, send):
        request_id = self.correlation["X-Request-Id"]
        frames = asyncio.Queue(maxsize=1)
        client_info, rank = self.prefill
        decode_payload = dict(
            self.payload,
            kv_transfer_params={
                "do_remote_decode": False,
                "do_remote_prefill": True,
                "remote_bootstrap_addr": client_info["bootstrap_addr"],
                "remote_engine_id": self.correlation["X-Remote-Engine-Id"],
                "transfer_id": self.correlation["X-Transfer-Id"],
            },
        )
        p_task = asyncio.create_task(
            send_request_to_service(
                client_info, rank, self.endpoint, self.payload, request_id
            )
        )

        async def decode():
            # On an already determined Prefill failure, skip the Decode POST.
            if p_task.done() and p_task.exception() is not None:
                log_lifecycle(request_id, "decode", "skipped")
                return
            await read_decode(
                self.decode, self.endpoint, decode_payload, request_id, frames
            )

        d_task = asyncio.create_task(decode())

        def cancel_decode_on_failure(task):
            if (
                not task.cancelled()
                and task.exception() is not None
                and not d_task.done()
                and not d_task.cancelling()
            ):
                d_task.cancel()

        p_task.add_done_callback(cancel_decode_on_failure)
        started = False
        frame_task = None
        error = None
        try:
            while True:
                frame_task = asyncio.create_task(frames.get())
                if not p_task.done():
                    await asyncio.wait(
                        (p_task, frame_task), return_when=asyncio.FIRST_COMPLETED
                    )
                if p_task.done() and p_task.exception() is not None:
                    error = "prefill_failed"
                    break
                body, kind = await frame_task
                if kind == "complete" and not p_task.done():
                    # Decode finished or drained first. Resolve Prefill before
                    # committing success, including for non-streaming requests.
                    await asyncio.wait((p_task,))
                if p_task.done() and p_task.exception() is not None:
                    error = "prefill_failed"
                elif kind == "decode_failed":
                    error = kind
                if error:
                    break
                if not started:
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 200,
                            "headers": self.raw_headers,
                        }
                    )
                    started = True
                    # Slow downstream writes can race a Prefill failure.
                    if p_task.done() and p_task.exception() is not None:
                        error = "prefill_failed"
                        break
                terminal = kind != "frame"
                await send(
                    {
                        "type": "http.response.body",
                        "body": body,
                        "more_body": not terminal,
                    }
                )
                if terminal:
                    break

            if error:
                log_lifecycle(
                    request_id, "proxy", "failed", code=error, started=started
                )
                payload = {
                    "error": {
                        "type": "upstream_error",
                        "code": error,
                        "message": "Prefill request failed"
                        if error == "prefill_failed"
                        else "Decode request failed",
                        "request_id": request_id,
                        "transfer_id": self.correlation["X-Transfer-Id"],
                    }
                }
                if started:
                    body = b"data: " + json.dumps(payload).encode() + b"\n\n"
                    await send(
                        {"type": "http.response.body", "body": body, "more_body": False}
                    )
                else:
                    await JSONResponse(
                        payload, status_code=502, headers=self.correlation
                    )(scope, receive, send)
        finally:
            tasks = [p_task, d_task]
            if frame_task is not None:
                tasks.append(frame_task)
            # The Prefill callback may have already requested Decode cancellation.
            # Avoid interrupting the response context while it handles cancellation.
            p_task.remove_done_callback(cancel_decode_on_failure)
            for task in tasks:
                if not task.done() and not task.cancelling():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            log_lifecycle(request_id, "proxy", "closed", started=started)


async def _handle_completions(api: str, request: Request):
    if not app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="Service Unavailable")

    payload = await request.json()
    request_id = str(uuid.uuid4())
    client_id = request.headers.get("X-Request-Id", "")
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", client_id):
        client_id = ""
    prefill = get_next_client(request.app, "prefill")
    client_info, rank = prefill
    decode = get_next_client(request.app, "decode")
    engine_id = client_info["dp_engine_id"][rank]
    headers = {
        "X-Request-Id": request_id,
        "X-Transfer-Id": f"xfer-{request_id}",
        "X-Prefill-DP": str(rank),
        "X-Remote-Engine-Id": engine_id,
    }
    if client_id:
        headers["X-Client-Request-Id"] = client_id
    log_lifecycle(
        request_id,
        "proxy",
        "route",
        client_request_id=client_id or None,
        prefill_dp=rank,
        remote_engine_id=engine_id,
        prefill_origin=str(client_info["client"].base_url),
        decode_origin=str(decode["client"].base_url),
    )
    return CoordinatedResponse(prefill, decode["client"], api, payload, headers)


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/v1/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/v1/chat/completions", request)


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
