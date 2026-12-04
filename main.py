"""Deriv sniper process: candle stream, signal alerts, and live mobile/web dashboard."""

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
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from config import SYMBOLS, load_settings
from deriv_client import DerivStream
from strategy import SniperEngine

logger = logging.getLogger("deriv_sniper")

STARTUP_TEXT = "🟢 Deriv Sniper Bot Online (R_75 & R_25)"
TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
FATAL_HTTP = {400, 401, 403, 404}

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Deriv Sniper Dashboard (R_75 & R_25)</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b0f19; color: #f1f5f9; margin: 0; padding: 16px; }
  .container { max-width: 680px; margin: 0 auto; }
  .header { display: flex; justify-content: space-between; align-items: center; background: #131b2e; padding: 16px 20px; border-radius: 14px; border: 1px solid #1e293b; margin-bottom: 16px; }
  .title { font-size: 18px; font-weight: 700; }
  .badge { padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; text-transform: uppercase; }
  .badge.live { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid #059669; }
  .badge.warn { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid #d97706; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 16px; }
  .card { background: #131b2e; padding: 16px; border-radius: 14px; border: 1px solid #1e293b; }
  .label { font-size: 12px; color: #94a3b8; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.5px; }
  .price { font-size: 24px; font-weight: 800; color: #38bdf8; }
  .sub { font-size: 12px; color: #64748b; margin-top: 4px; }
  .btn { width: 100%; background: #2563eb; color: white; border: none; padding: 14px; border-radius: 12px; font-size: 15px; font-weight: 700; cursor: pointer; margin-bottom: 16px; }
  .btn:active { background: #1d4ed8; }
  .btn:disabled { background: #334155; cursor: not-allowed; }
  .log-box { background: #131b2e; padding: 16px; border-radius: 14px; border: 1px solid #1e293b; }
  .log-item { padding: 10px 0; border-bottom: 1px solid #1e293b; font-size: 13px; white-space: pre-wrap; }
  .log-item:last-child { border-bottom: none; }
  .toast { text-align: center; font-size: 13px; color: #34d399; margin-bottom: 12px; min-height: 18px; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <div class="title">Deriv Sniper Bot</div>
      <div class="sub">Timeframes: 1D • 4H • 1H • 15m • 5m • 1m</div>
    </div>
    <span id="status-badge" class="badge warn">Loading...</span>
  </div>
  <div class="grid">
    <div class="card">
      <div class="label">Volatility 75 (R_75)</div>
      <div id="price-R_75" class="price">--</div>
      <div class="sub">Live Stream Feed</div>
    </div>
    <div class="card">
      <div class="label">Volatility 25 (R_25)</div>
      <div id="price-R_25" class="price">--</div>
      <div class="sub">Live Stream Feed</div>
    </div>
  </div>
  <div class="card" style="margin-bottom: 16px;">
    <div class="label">Engine Health & Keep-Alive</div>
    <div id="streams-info" style="font-size: 14px; font-weight: 600;">Checking streams...</div>
    <div class="sub">Keep this tab open on your phone or Chrome to keep Render active 24/7.</div>
  </div>
  <button id="test-btn" class="btn" onclick="sendTestSignal()">Send Test Signal to Telegram</button>
  <div id="toast" class="toast"></div>
  <div class="log-box">
    <div class="label">Recent Signals Sent</div>
    <div id="signals-list"><div class="sub">No signals triggered yet — scanning for strict sniper structure...</div></div>
  </div>
</div>
<script>
async function refreshStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    const badge = document.getElementById('status-badge');
    if (data.deriv === 'live') {
      badge.textContent = 'LIVE • SCANNING';
      badge.className = 'badge live';
    } else {
      badge.textContent = data.deriv.toUpperCase();
      badge.className = 'badge warn';
    }
    document.getElementById('price-R_75').textContent = data.prices.R_75 !== null ? data.prices.R_75 : 'Waiting...';
    document.getElementById('price-R_25').textContent = data.prices.R_25 !== null ? data.prices.R_25 : 'Waiting...';
    document.getElementById('streams-info').textContent =
      `Active Timeframe Streams: ${data.streams} / 12  |  Last Ping: ${new Date().toLocaleTimeString()}`;
    const list = document.getElementById('signals-list');
    if (data.recent_signals && data.recent_signals.length > 0) {
      list.innerHTML = data.recent_signals.map(s => `<div class="log-item">${s}</div>`).join('');
    }
  } catch (e) {
    document.getElementById('status-badge').textContent = 'WAKING UP...';
  }
}
async function sendTestSignal() {
  const btn = document.getElementById('test-btn');
  const toast = document.getElementById('toast');
  btn.disabled = true;
  toast.textContent = 'Sending test alert to Telegram...';
  try {
    const res = await fetch('/api/test-telegram', { method: 'POST' });
    const data = await res.json();
    toast.textContent = data.ok ? '✅ Test alert delivered to your Telegram!' : '❌ Failed: ' + data.error;
  } catch (e) {
    toast.textContent = '❌ Network error sending test alert.';
  }
  btn.disabled = false;
  setTimeout(() => { toast.textContent = ''; }, 5000);
}
refreshStatus();
setInterval(refreshStatus, 5000);
</script>
</body>
</html>
"""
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

    def send_sync(self, text: str, parse_mode: str | None = None) -> None:
        self._post(text, parse_mode)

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

        def do_GET(self) -> None:
            if self.path == "/api/status":
                self._send_json(self._status_payload(), include_body=True)
            else:
                self._send_html(DASHBOARD_HTML, include_body=True)

        def do_HEAD(self) -> None:
            if self.path == "/api/status":
                self._send_json(self._status_payload(), include_body=False)
            else:
                self._send_html(DASHBOARD_HTML, include_body=False)

        def do_POST(self) -> None:
            if self.path == "/api/test-telegram":
                telegram = holder.get("telegram")
                if telegram is None:
                    self._send_json({"ok": False, "error": "Telegram not initialized"}, True)
                    return
                try:
                    telegram.send_sync(
                        "🧪 *Test Alert from Deriv Sniper Dashboard*\n"
                        "Your connection between Render, Deriv, and Telegram is working 100%!",
                        parse_mode="Markdown",
                    )
                    self._send_json({"ok": True}, True)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, True)
            else:
                self.send_response(404)
                self.end_headers()

        def _status_payload(self) -> dict:
            client = holder.get("client")
            prices = {}
            for sym in SYMBOLS:
                fn = getattr(client, "latest_price", None)
                prices[sym] = fn(sym) if callable(fn) else None
            return {
                "status": "ok",
                "service": "deriv-sniper",
                "symbols": list(SYMBOLS),
                "deriv": getattr(client, "state", "starting"),
                "streams": getattr(client, "ready_count", 0),
                "prices": prices,
                "recent_signals": list(holder.get("recent_signals", [])),
            }

        def _send_json(self, payload: dict, include_body: bool) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw) if include_body else 0))
            self.end_headers()
            if include_body:
                self.wfile.write(raw)

        def _send_html(self, html: str, include_body: bool) -> None:
            raw = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw) if include_body else 0))
            self.end_headers()
            if include_body:
                self.wfile.write(raw)

        def log_message(self, fmt: str, *args) -> None:
            logger.debug("health " + fmt, *args)

    server = HealthServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, name="health", daemon=True)
    thread.start()
    logger.info("Dashboard & health server listening on %s:%s", host, port)
    return server


async def _serve(holder: dict) -> None:
    settings = holder["settings"]
    telegram = Telegram(settings.telegram_bot_token, settings.telegram_chat_id)
    holder["telegram"] = telegram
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
        holder["recent_signals"].appendleft(text)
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
    holder: dict = {
        "settings": settings,
        "client": None,
        "telegram": None,
        "recent_signals": deque(maxlen=15),
    }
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
