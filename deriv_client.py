"""Deriv public WebSocket client for R_75 and R_25 candles.

One connection loads ticks_history for every symbol and timeframe, then keeps
the OHLC subscription open. Protocol pings and application-level ping/pong
hold the socket open. Any drop resubscribes with exponential backoff.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

import websockets

from config import (
    GRANULARITY_TO_NAME,
    HISTORY_COUNT,
    HISTORY_TIMEOUT_SECONDS,
    MAX_CANDLES,
    PING_INTERVAL_SECONDS,
    RECONNECT_MAX_SECONDS,
    RECONNECT_MIN_SECONDS,
    TIMEFRAMES,
)

logger = logging.getLogger(__name__)

OnCandleClose = Callable[[str, int, int], Awaitable[None]]


@dataclass(frozen=True)
class Candle:
    epoch: int
    open: float
    high: float
    low: float
    close: float


@dataclass
class Book:
    granularity: int
    closed: list[Candle]
    forming: Candle | None = None
    pip_size: int | None = None


def _as_candle(payload: dict) -> Candle:
    epoch = payload.get("epoch", payload.get("open_time"))
    return Candle(
        epoch=int(epoch),
        open=float(payload["open"]),
        high=float(payload["high"]),
        low=float(payload["low"]),
        close=float(payload["close"]),
    )


class DerivStream:
    """Keep a full closed-candle book for each symbol and timeframe."""

    def __init__(
        self,
        app_id: str,
        symbols: tuple[str, ...],
        on_candle_close: OnCandleClose,
        ws_url: str | None = None,
    ) -> None:
        self._app_id = app_id
        self._symbols = symbols
        self._grans = tuple(TIMEFRAMES.values())
        self._keys = tuple((symbol, gran) for symbol in symbols for gran in self._grans)
        self._on_candle_close = on_candle_close
        self._ws_url = ws_url or (
            f"wss://ws.derivws.com/websockets/v3?app_id={app_id}"
        )
        self._books: dict[str, dict[int, Book]] = {
            symbol: {gran: Book(granularity=gran, closed=[]) for gran in self._grans}
            for symbol in symbols
        }
        self._ready: dict[tuple[str, int], asyncio.Event] = {}
        self._failures: dict[tuple[str, int], str] = {}
        self._subs: dict[str, tuple[str, int]] = {}
        self._seen: set[tuple[str, int]] = set()
        self._tasks: set[asyncio.Task] = set()
        self._send_lock = asyncio.Lock()
        self._stopped = asyncio.Event()
        self._req_id = 1
        self._announced = False
        self.state = "starting"
        self.ready_count = 0

    def stop(self) -> None:
        self._stopped.set()
        self.state = "stopped"

    def pip_size(self, symbol: str) -> int:
        for book in self._books.get(symbol, {}).values():
            if book.pip_size is not None:
                return book.pip_size
        return 2

    def latest_price(self, symbol: str) -> float | None:
        book = self._books.get(symbol, {}).get(60)
        if not book:
            return None
        if book.forming is not None:
            return book.forming.close
        if book.closed:
            return book.closed[-1].close
        return None

    def closed_candles(self, symbol: str, as_of: int) -> dict[int, list[Candle]]:
        """Closed candles visible at unix time `as_of`."""
        snapshot: dict[int, list[Candle]] = {}
        for gran, book in self._books.get(symbol, {}).items():
            rows = list(book.closed)
            forming = book.forming
            if forming is not None and forming.epoch + gran <= as_of:
                if not rows or rows[-1].epoch != forming.epoch:
                    rows.append(forming)
            rows.sort(key=lambda candle: candle.epoch)
            snapshot[gran] = rows
        return snapshot

    async def run(self) -> None:
        self._ensure_events()
        delay = RECONNECT_MIN_SECONDS
        while not self._stopped.is_set():
            started = time.monotonic()
            try:
                await self._session()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Deriv connection lost: %s", exc)
            if self._stopped.is_set():
                break
            if time.monotonic() - started >= 30:
                delay = RECONNECT_MIN_SECONDS
            self.state = "reconnecting"
            logger.info("Reconnecting to Deriv in %ss", delay)
            try:
                await asyncio.wait_for(self._stopped.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            delay = min(delay * 2, RECONNECT_MAX_SECONDS)

    def _ensure_events(self) -> None:
        for key in self._keys:
            if key not in self._ready:
                self._ready[key] = asyncio.Event()

    async def _session(self) -> None:
        self._ensure_events()
        self._failures.clear()
        self.state = "connecting"
        logger.info("Connecting to Deriv market data")
        async with websockets.connect(
            self._ws_url,
            origin="https://deriv.com",
            user_agent_header=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            ping_interval=20,
            ping_timeout=20,
            close_timeout=5,
            open_timeout=20,
            max_queue=256,
            max_size=8 * 1024 * 1024,
        ) as ws:
            reader = asyncio.create_task(self._read_loop(ws), name="deriv-reader")
            pinger = asyncio.create_task(self._ping_loop(ws), name="deriv-ping")
            stop_wait = asyncio.create_task(self._stopped.wait(), name="deriv-stop")
            try:
                await self._subscribe_all(ws)
                self.state = "live"
                done, _pending = await asyncio.wait(
                    {reader, stop_wait},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if reader in done and not self._stopped.is_set():
                    error = reader.exception()
                    if error:
                        raise error
                    raise ConnectionError("Deriv socket closed")
            finally:
                for task in (reader, pinger, stop_wait):
                    task.cancel()
                for task in (reader, pinger, stop_wait):
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
                with contextlib.suppress(Exception):
                    await ws.close()

    async def _subscribe_all(self, ws) -> None:
        for symbol, gran in self._keys:
            self._ready[(symbol, gran)].clear()
            self._failures.pop((symbol, gran), None)
            await self._send(
                ws,
                {
                    "ticks_history": symbol,
                    "adjust_start_time": 1,
                    "count": HISTORY_COUNT[gran],
                    "end": "latest",
                    "granularity": gran,
                    "style": "candles",
                    "subscribe": 1,
                    "req_id": self._req_id,
                    "passthrough": {"symbol": symbol, "granularity": gran},
                },
            )
            self._req_id += 1
            await self._wait_history(symbol, gran)
            await asyncio.sleep(0.25)
        self.ready_count = len(self._seen)
        if self.ready_count == len(self._keys) and not self._announced:
            self._announced = True
            logger.info("All %d candle streams are live", len(self._keys))

    async def _wait_history(self, symbol: str, gran: int) -> None:
        key = (symbol, gran)
        try:
            await asyncio.wait_for(
                self._ready[key].wait(),
                timeout=HISTORY_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as exc:
            label = GRANULARITY_TO_NAME.get(gran, str(gran))
            raise TimeoutError(f"No candle history for {symbol} {label}") from exc
        failure = self._failures.get(key)
        if failure:
            label = GRANULARITY_TO_NAME.get(gran, str(gran))
            raise RuntimeError(f"Deriv rejected {symbol} {label}: {failure}")

    async def _ping_loop(self, ws) -> None:
        while not self._stopped.is_set():
            try:
                await asyncio.wait_for(
                    self._stopped.wait(),
                    timeout=PING_INTERVAL_SECONDS,
                )
            except asyncio.TimeoutError:
                await self._send(ws, {"ping": 1})

    async def _send(self, ws, payload: dict) -> None:
        raw = json.dumps(payload)
        async with self._send_lock:
            await ws.send(raw)

    async def _read_loop(self, ws) -> None:
        async for raw in ws:
            if self._stopped.is_set():
                return
            data = json.loads(raw)
            msg_type = data.get("msg_type")
            if msg_type == "ping" or msg_type == "pong":
                continue
            error = data.get("error")
            if error:
                passthrough = data.get("passthrough") or {}
                symbol = passthrough.get("symbol")
                gran = passthrough.get("granularity")
                msg = error.get("message", str(error))
                if symbol and gran:
                    key = (symbol, int(gran))
                    self._failures[key] = msg
                    if key in self._ready:
                        self._ready[key].set()
                else:
                    logger.warning("Deriv API error: %s", msg)
                continue

            if msg_type == "candles":
                self._handle_candles(data)
