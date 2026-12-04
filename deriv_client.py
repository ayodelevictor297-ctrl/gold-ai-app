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

    def closed_candles(self, symbol: str, as_of: int) -> dict[int, list[Candle]]:
        """Closed candles visible at unix time `as_of`.

        A forming bar whose close time has already arrived is included. That
        covers the case where the 1m close is processed before the matching
        5m or 15m OHLC message.
        """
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
            await asyncio.sleep(0.15)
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
                return
            except asyncio.TimeoutError:
                pass
            try:
                await self._send(ws, {"ping": 1})
            except Exception:
                return

    async def _send(self, ws, payload: dict) -> None:
        async with self._send_lock:
            await ws.send(json.dumps(payload))

    async def _read_loop(self, ws) -> None:
        async for raw in ws:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Ignoring a non-JSON Deriv frame")
                continue
            if not isinstance(message, dict):
                continue
            if message.get("error"):
                self._on_error(message)
                continue
            kind = message.get("msg_type")
            if kind == "candles":
                self._on_history(message)
            elif kind == "ohlc":
                self._on_ohlc(message)

    def _on_error(self, message: dict) -> None:
        error = message.get("error") or {}
        text = str(error.get("message") or error.get("code") or "unknown error")
        symbol, gran = self._route(message)
        if symbol and gran is not None:
            key = (symbol, gran)
            self._failures[key] = text
            event = self._ready.get(key)
            if event is not None:
                event.set()
        logger.error("Deriv API error: %s", text)

    def _route(self, message: dict) -> tuple[str | None, int | None]:
        echo = message.get("echo_req") or {}
        symbol = echo.get("ticks_history")
        gran = echo.get("granularity")
        passed = echo.get("passthrough") or message.get("passthrough") or {}
        if not symbol:
            symbol = passed.get("symbol")
        if gran is None:
            gran = passed.get("granularity")
        if symbol is None or gran is None:
            sub_id = (message.get("subscription") or {}).get("id")
            if sub_id in self._subs:
                return self._subs[sub_id]
            return None, None
        return str(symbol), int(gran)

    def _on_history(self, message: dict) -> None:
        symbol, gran = self._route(message)
        if symbol not in self._books or gran not in self._books.get(symbol, {}):
            return
        rows: list[Candle] = []
        for item in message.get("candles") or []:
            if isinstance(item, dict) and "open" in item:
                rows.append(_as_candle(item))
        rows.sort(key=lambda candle: candle.epoch)
        deduped: list[Candle] = []
        for candle in rows:
            if deduped and deduped[-1].epoch == candle.epoch:
                deduped[-1] = candle
            else:
                deduped.append(candle)
        book = self._books[symbol][gran]
        if deduped:
            book.forming = deduped[-1]
            book.closed = deduped[:-1][-MAX_CANDLES:]
        pip = message.get("pip_size")
        if pip is not None:
            with contextlib.suppress(TypeError, ValueError):
                book.pip_size = max(0, int(float(pip)))
        sub_id = (message.get("subscription") or {}).get("id")
        if sub_id:
            self._subs[str(sub_id)] = (symbol, gran)
        label = GRANULARITY_TO_NAME.get(gran, str(gran))
        if not deduped:
            self._failures[(symbol, gran)] = "empty candle history"
            logger.error("Empty candle history for %s %s", symbol, label)
        else:
            self._seen.add((symbol, gran))
            self.ready_count = len(self._seen)
            logger.info(
                "Loaded %s %s history: %d closed candles",
                symbol,
                label,
                len(book.closed),
            )
        event = self._ready.get((symbol, gran))
        if event is not None:
            event.set()

    def _on_ohlc(self, message: dict) -> None:
        payload = message.get("ohlc")
        if not isinstance(payload, dict):
            return
        symbol = payload.get("symbol")
        gran = payload.get("granularity")
        if symbol is None or gran is None:
            sub_id = (message.get("subscription") or {}).get("id")
            symbol, gran = self._subs.get(str(sub_id), (None, None))
        if symbol not in self._books or gran is None:
            return
        gran = int(gran)
        book = self._books[symbol].get(gran)
        if book is None or "open" not in payload:
            return
        candle = _as_candle(payload)
        if book.forming is None:
            book.forming = candle
            return
        if candle.epoch == book.forming.epoch:
            book.forming = candle
            return
        if candle.epoch < book.forming.epoch:
            return
        closed = book.forming
        close_time = closed.epoch + gran
        if book.closed and book.closed[-1].epoch == closed.epoch:
            book.closed[-1] = closed
        else:
            book.closed.append(closed)
        if len(book.closed) > MAX_CANDLES:
            del book.closed[: len(book.closed) - MAX_CANDLES]
        book.forming = candle
        # Ignore the roll that only catches history up to the live bar.
        if close_time < time.time() - gran:
            return
        self._schedule_close(symbol, gran, closed.epoch)

    def _schedule_close(self, symbol: str, gran: int, epoch: int) -> None:
        task = asyncio.create_task(
            self._dispatch_close(symbol, gran, epoch),
            name=f"close-{symbol}-{gran}-{epoch}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _dispatch_close(self, symbol: str, gran: int, epoch: int) -> None:
        try:
            await self._on_candle_close(symbol, gran, epoch)
        except Exception:
            logger.exception("Candle close handler failed for %s %s", symbol, gran)
