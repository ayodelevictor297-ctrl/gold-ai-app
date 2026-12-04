"""Deriv sniper process: candle stream, signal alerts, Render health port.

Start command on Render: python main.py
Required environment: DERIV_APP_ID, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID.
Bind address is 0.0.0.0 and the port is PORT, or 10000 when PORT is unset.
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from config import SYMBOLS, load_settings
from deriv_client import DerivStream
from strategy import SniperEngine

logger = logging.getLogger("deriv_sniper")

STARTUP_TEXT = "🟢 Deriv Sniper Bot Online (R_75 & R_25)"
TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
FATAL_HTTP = {400, 401, 403, 404}


class HealthServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _configure_logging() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime


def _normalize_chat_id(value: str) -> str | int:
    text = value.strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return text


class Telegram:
    def __init__(self, token: str, chat_id: str) -> None:
        self._token = token
        self._chat_id = _normalize_chat_id(chat_id)

    async def send(self, text: str, parse_mode: str | None = None, attempts: int = 4) -> None:
        delay = 1.0
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                await asyncio.to_thread(self._post, text, parse_mode)
                return
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                logger.error("Telegram HTTP %s: %s", exc.code, detail)
                if exc.code in FATAL_HTTP:
                    raise
                last_error = exc
            except Exception as exc:
                logger.warning("Telegram send failed (%s/%s): %s", attempt, attempts, exc)
                last_error = exc
            if attempt < attempts:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 15.0)
        if last_error:
            raise last_error

    def _post(self, text: str, parse_mode: str | None) -> None:
        body: dict[str, object] = {
            "chat_id": self._chat_id,
            "text": text,
            "disable_web_page_preview": True,
        }
        if parse_mode:
            body["parse_mode"] = parse_mode
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            TELEGRAM_URL.format(token=self._token),
            data=payload,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            response.read()


def start_health_server(host: str, port: int, holder: dict) -> HealthServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802
            self._respond(include_body=True)

        def do_HEAD(self) -> None:  # noqa: N802
            self._respond(include_body=False)

        def _respond(self, include_body: bool) -> None:
            client = holder.get("client")
            payload = {
                "status": "ok",
                "service": "deriv-sniper",
                "symbols": list(SYMBOLS),
                "deriv": getattr(client, "state", "starting"),
                "streams": getattr(client, "ready_count", 0),
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw) if include_body else 0))
            self.end_headers()
            if include_body:
                self.wfile.write(raw)

        def log_message(self, fmt: str, *args) -> None:
            logger.debug("health " + fmt, *args)

    server = HealthServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, name="health", daemon=True)
    thread.start()
    logger.info("Health server listening on %s:%s", host, port)
    return server


async def _serve(holder: dict) -> None:
    settings = holder["settings"]
    telegram = Telegram(settings.telegram_bot_token, settings.telegram_chat_id)
    engine = SniperEngine()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop(signum, _frame) -> None:
        logger.info("Received signal %s", signum)
        loop.call_soon_threadsafe(stop.set)

    signal.signal(signal.SIGINT, _request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _request_stop)

    try:
        await telegram.send(STARTUP_TEXT)
        logger.info("Startup alert delivered")
    except urllib.error.HTTPError:
        raise SystemExit("Telegram rejected the startup message; check the bot token and chat id")
    except Exception:
        logger.exception("Startup alert was not delivered; signal alerts will retry")

    async def on_candle_close(symbol: str, granularity: int, epoch: int) -> None:
        if stop.is_set() or granularity != 60:
            return
        client = holder["client"]
        if client.ready_count < len(SYMBOLS) * 6:
            return
        books = client.closed_candles(symbol, epoch + granularity)
        signal_alert = engine.evaluate(symbol, books, pip_size=client.pip_size(symbol))
        if signal_alert is None:
            return
        text = signal_alert.markdown()
        try:
            await telegram.send(text, parse_mode="Markdown")
        except Exception:
            logger.exception("Failed to deliver %s %s alert", signal_alert.side, symbol)
            return
        engine.commit(signal_alert)
        logger.info(
            "Alert %s %s entry=%s sl=%s tp1=%s tp2=%s",
            signal_alert.side,
            symbol,
            signal_alert.entry,
            signal_alert.stop_loss,
            signal_alert.tp1,
            signal_alert.tp2,
        )

    client = DerivStream(
        app_id=settings.deriv_app_id,
        symbols=SYMBOLS,
        on_candle_close=on_candle_close,
        ws_url=settings.deriv_ws_url,
    )
    holder["client"] = client
    runner = asyncio.create_task(client.run(), name="deriv-stream")
    await stop.wait()
    logger.info("Shutting down")
    client.stop()
    try:
        await asyncio.wait_for(runner, timeout=10)
    except asyncio.TimeoutError:
        runner.cancel()
        try:
            await runner
        except asyncio.CancelledError:
            pass


def main() -> None:
    _configure_logging()
    settings = load_settings()
    logger.info(
        "Deriv sniper starting for %s (signals only, no orders)",
        ", ".join(SYMBOLS),
    )
    holder: dict = {"settings": settings, "client": None}
    server = start_health_server(settings.health_host, settings.health_port, holder)
    try:
        asyncio.run(_serve(holder))
    except KeyboardInterrupt:
        logger.info("Stopped")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
