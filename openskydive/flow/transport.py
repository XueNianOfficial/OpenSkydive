"""One isolated canvas. Accept only fixed-size pixels from this experiment's page."""

import asyncio
import secrets
import struct
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..relay import HEIGHT, WIDTH

BODY = Path(__file__).with_name("page.html").read_bytes()
HEADER = struct.Struct("<ddd")
SIZE = HEADER.size + WIDTH * HEIGHT


def now():
    return perf_counter() * 1000


def unpack(raw):
    pts, start, ready = HEADER.unpack_from(raw)
    rgba = np.frombuffer(raw, dtype=np.uint8, offset=HEADER.size).reshape(
        HEIGHT // 2, WIDTH // 2, 4
    )
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB), {
        "pts": pts,
        "start": start,
        "ready": ready,
    }


def identify(frame):
    """Instrumentation pixels, excluded from the Reader's view."""
    if frame.shape != (HEIGHT // 2, WIDTH // 2, 3):
        raise ValueError("unexpected image dimensions")
    a = frame[4, 3:96:6, 0]
    if a[0] < 192 or a[1] > 64 or ((a > 64) & (a < 192)).any():
        return 0
    return sum(int(v > 127) << index for index, v in enumerate(a[2:]))


def clean(frame):
    result = frame.copy()
    result[:8, :96] = [20, 37, 65]
    return result


@asynccontextmanager
async def page_source(offer):
    """No filesystem serving or user traffic. Close each loopback request after use."""
    path = "/" + secrets.token_urlsafe(20) + "/"
    clients = set()

    async def client(reader, writer):
        task = asyncio.current_task()
        clients.add(task)
        try:
            async with asyncio.timeout(4):
                raw = await reader.readuntil(b"\r\n\r\n")
                first, *headers = raw.decode("ascii").split("\r\n")
                fields = {
                    k.lower(): v.strip()
                    for h in headers
                    if h
                    for k, _, v in [h.partition(":")]
                }
                if fields.get("host") != host or "transfer-encoding" in fields:
                    return
                if first == f"GET {path} HTTP/1.1":
                    response = BODY
                elif (
                    first == f"POST {path}frame HTTP/1.1"
                    and fields.get("origin") == origin
                    and fields.get("content-length") == str(SIZE)
                    and fields.get("content-type") == "application/octet-stream"
                ):
                    payload = await reader.readexactly(SIZE)
                    frame, meta = unpack(payload)
                    offer(frame, now(), meta)
                    response = b""
                else:
                    return
                writer.write(
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\nCache-Control: no-store\r\n"
                    b"Content-Type: text/html; charset=utf-8\r\n"
                    + f"Content-Length: {len(response)}\r\n\r\n".encode()
                    + response
                )
                await writer.drain()
        except (
            ConnectionError,
            TimeoutError,
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            UnicodeError,
        ):
            pass
        finally:
            clients.discard(task)
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    server = await asyncio.start_server(client, "127.0.0.1", 0, limit=8192)
    host = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
    origin = f"http://{host}"
    try:
        yield origin + path
    finally:
        server.close()
        for task in tuple(clients):
            task.cancel()
        if clients:
            await asyncio.gather(*clients, return_exceptions=True)
        await server.wait_closed()
