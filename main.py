import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import websockets
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from openai import OpenAI
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Logging & App Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("SignalProEngine")

app = FastAPI(title="SignalPro High-Confluence Engine")

TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
FEED_SECRET = os.getenv("FEED_SECRET", "").strip()

# Temporary test credentials (rotate to env vars before live funds)
DERIV_APP_ID = os.getenv("DERIV_APP_ID", "3561ZJZEkaRJhonlU8aeP").strip()
DERIV_PAT = os.getenv(
    "DERIV_TOKEN",
    "pat_43f630fceb4d336f3ac0f4bfe43f51c767ac6cb0e447a2ffed55da030dbaba6b",
).strip()

DERIV_WS_ENDPOINTS = [
    "wss://api.derivws.com/trading/v1/options/ws/public",
    f"wss://ws.derivws.com/websockets/v3?app_id={DERIV_APP_ID}",
    f"wss://frontend.derivws.com/websockets/v3?app_id={DERIV_APP_ID}",
]

openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# Tracked Instruments (24/7 Synthetics + Gold & Bitcoin)
ASSETS: List[Dict[str, str]] = [
    {"name": "Gold", "symbol": "XAU/USD", "source": "twelvedata", "category": "Commodity"},
    {"name": "Bitcoin", "symbol": "BTC/USD", "source": "twelvedata", "category": "Crypto"},
    {"name": "Volatility 75 Index", "symbol": "R_75", "source": "deriv", "category": "Synthetic"},
    {"name": "Volatility 100 Index", "symbol": "R_100", "source": "deriv", "category": "Synthetic"},
    {"name": "Volatility 25 Index", "symbol": "R_25", "source": "deriv", "category": "Synthetic"},
    {"name": "Volatility 10 Index", "symbol": "R_10", "source": "deriv", "category": "Synthetic"},
]

# In-memory caches
LATEST_RESULTS: Dict[str, Dict[str, Any]] = {}
RELAY_CANDLE_CACHE: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
LAST_SCAN_TIME: str = "Initializing..."
LAST_RELAY_PUSH: str = "Never"

# ---------------------------------------------------------------------------
# Strategy Parameters (High-Confluence Gate)
# ---------------------------------------------------------------------------
ADX_MIN = 22.0
RSI_LONG_MIN, RSI_LONG_MAX = 52.0, 70.0
RSI_SHORT_MIN, RSI_SHORT_MAX = 30.0, 48.0
MIN_ATR_PCT = 0.0008  # 0.08% minimum volatility floor


class DerivIngestPayload(BaseModel):
    candles_by_symbol: Dict[str, Dict[str, List[Dict[str, Any]]]]
    force_broadcast: bool = False


# ---------------------------------------------------------------------------
# Market Data Fetchers
# ---------------------------------------------------------------------------
def fetch_twelvedata_candles(symbol: str, interval: str, outputsize: int = 120) -> Optional[pd.DataFrame]:
    if not TWELVE_DATA_API_KEY:
        logger.error("TWELVE_DATA_API_KEY is missing in environment variables.")
        return None

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVE_DATA_API_KEY,
        "format": "JSON",
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        data = resp.json()
        if "values" not in data:
            logger.warning(f"Twelve Data error for {symbol} ({interval}): {data.get('message', data)}")
            return None

        df = pd.DataFrame(data["values"])
        df = df.iloc[::-1].reset_index(drop=True)
        for col in ["open", "high", "low", "close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df.dropna(subset=["open", "high", "low", "close"], inplace=True)
        return df
    except Exception as exc:
        logger.error(f"Twelve Data request failed for {symbol} ({interval}): {exc}")
        return None


def _candles_to_df(candles: List[Dict[str, Any]]) -> Optional[pd.DataFrame]:
    if not candles:
        return None
    df = pd.DataFrame(candles)
    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            return None
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    return df.reset_index(drop=True) if len(df) > 0 else None


async def fetch_all_deriv_candles(symbols: List[str], count: int = 120) -> Dict[str, Dict[str, Optional[pd.DataFrame]]]:
    """Fetch Deriv candles via new public/PAT WebSocket endpoint, falling back to legacy WS or relay cache."""
    results: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {
        sym: {"1h": None, "15m": None} for sym in symbols
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Authorization": f"Bearer {DERIV_PAT}",
        "Deriv-App-ID": DERIV_APP_ID,
    }
    req_counter = 1
    direct_ok = False

    for ws_url in DERIV_WS_ENDPOINTS:
        try:
            async with websockets.connect(
                ws_url,
                origin="https://app.deriv.com",
                additional_headers=headers,
                open_timeout=15,
                close_timeout=5,
            ) as ws:
                logger.info(f"Connected to Deriv WS: {ws_url}")
                for sym in symbols:
                    for tf_label, granularity in [("1h", 3600), ("15m", 900)]:
                        if results[sym][tf_label] is not None:
                            continue
                        payload = {
                            "ticks_history": sym,
                            "adjust_start_time": 1,
                            "count": count,
                            "end": "latest",
                            "granularity": granularity,
                            "style": "candles",
                            "req_id": req_counter,
                        }
                        req_counter += 1
                        await ws.send(json.dumps(payload))
                        raw = await asyncio.wait_for(ws.recv(), timeout=15)
                        data = json.loads(raw)

                        if "error" in data:
                            logger.warning(f"Deriv error on {ws_url} for {sym} ({tf_label}): {data['error']}")
                            continue

                        candles = data.get("candles", [])
                        logger.info(f"Deriv {sym} ({tf_label}) fetched {len(candles)} candles from {ws_url}")
                        df = _candles_to_df(candles)
                        if df is not None:
                            results[sym][tf_label] = df
                        await asyncio.sleep(0.15)

            if all(results[s]["1h"] is not None and results[s]["15m"] is not None for s in symbols):
                direct_ok = True
                break
        except Exception as exc:
            logger.warning(f"Deriv WS failed on {ws_url}: {type(exc).__name__}: {exc}")

    if not direct_ok and RELAY_CANDLE_CACHE:
        for sym in symbols:
            cached = RELAY_CANDLE_CACHE.get(sym, {})
            if results[sym]["1h"] is None and cached.get("1h"):
                results[sym]["1h"] = _candles_to_df(cached["1h"])
            if results[sym]["15m"] is None and cached.get("15m"):
                results[sym]["15m"] = _candles_to_df(cached["15m"])

    return results


# ---------------------------------------------------------------------------
# Technical Indicators (EMA, RSI, ATR, ADX)
# ---------------------------------------------------------------------------
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["ema_fast"] = close.ewm(span=20, adjust=False).mean()
    df["ema_slow"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-10)
    df["rsi"] = 100 - (100 / (1 + rs))

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    atr_smooth = df["atr"].replace(0, 1e-10)
    plus_di = 100 * (plus_dm.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean() / atr_smooth)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean() / atr_smooth)
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-10))
    df["adx"] = dx.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    return df


def classify_trend(df: pd.DataFrame) -> str:
    last = df.iloc[-1]
    if last["close"] > last["ema_fast"] and last["ema_fast"] > last["ema_slow"]:
        return "Bullish"
    if last["close"] < last["ema_fast"] and last["ema_fast"] < last["ema_slow"]:
        return "Bearish"
    return "Neutral"


def format_price(price: float) -> str:
    if price >= 1000:
        return f"{price:,.2f}"
    return f"{price:,.4f}"


# ---------------------------------------------------------------------------
# Qualitative Quant Note (GPT-4o-mini)
# ---------------------------------------------------------------------------
def generate_quant_note(
    asset_name: str,
    decision: str,
    trend_1h: str,
    trend_15m: str,
    adx: float,
    rsi: float,
    reason: str,
) -> str:
    fallback = f"High-confluence {decision} structure confirmed on {asset_name}."
    if not openai_client or not decision.startswith("SIGNAL"):
        return f"Confluence evaluated for {asset_name}."

    prompt = (
        f"You are an institutional quantitative trading analyst. Write a concise 1-sentence tactical note "
        f"(max 22 words) for {asset_name}: Decision={decision}, 1H={trend_1h}, 15m={trend_15m}, "
        f"ADX={adx:.1f}, RSI={rsi:.1f}. Context: {reason}."
    )
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=55,
            temperature=0.3,
        )
        content = response.choices[0].message.content
        return content.strip() if content else fallback
    except Exception as exc:
        logger.warning(f"OpenAI note skipped for {asset_name}: {exc}")
        return fallback


# ---------------------------------------------------------------------------
# Telegram Broadcaster
# ---------------------------------------------------------------------------
def send_telegram_message(text: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.warning("Telegram credentials missing; skipping broadcast.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
    }
    try:
        resp = requests.post(url, json=payload, timeout=12)
        if resp.status_code != 200:
            logger.error(f"Telegram API error ({resp.status_code}): {resp.text}")
    except Exception as exc:
        logger.error(f"Telegram send failed: {exc}")


# ---------------------------------------------------------------------------
# Core High-Confluence Evaluation Engine
# ---------------------------------------------------------------------------
async def evaluate_asset(
    asset: Dict[str, str],
    deriv_cache: Dict[str, Dict[str, Optional[pd.DataFrame]]],
) -> Dict[str, Any]:
    name = asset["name"]
    symbol = asset["symbol"]
    source = asset["source"]
    category = asset["category"]

    if source == "twelvedata":
        df_1h = await asyncio.to_thread(fetch_twelvedata_candles, symbol, "1h", 120)
        df_15m = await asyncio.to_thread(fetch_twelvedata_candles, symbol, "15min", 120)
    else:
        pair_data = deriv_cache.get(symbol, {})
        df_1h = pair_data.get("1h")
        df_15m = pair_data.get("15m")

    if df_1h is None or df_15m is None or len(df_1h) < 55 or len(df_15m) < 55:
        err_msg = (
            "Twelve Data feed unavailable (verify TWELVE_DATA_API_KEY in Render)."
            if source == "twelvedata"
            else "Awaiting Deriv candle feed (check Render logs for WS status)."
        )
        return {
            "name": name,
            "symbol": symbol,
            "category": category,
            "decision": "WAIT (DATA ERROR)",
            "is_signal": False,
            "price": 0.0,
            "price_str": "N/A",
            "trend_1h": "N/A",
            "trend_15m": "N/A",
            "adx": 0.0,
            "rsi": 0.0,
            "reason": err_msg,
            "quant_note": f"Awaiting clean data feed for {name}.",
        }

    df_1h = compute_indicators(df_1h)
    df_15m = compute_indicators(df_15m)

    trend_1h = classify_trend(df_1h)
    trend_15m = classify_trend(df_15m)

    last_15m = df_15m.iloc[-1]
    price = float(last_15m["close"])
    adx = float(last_15m["adx"])
    rsi = float(last_15m["rsi"])
    atr = float(last_15m["atr"])
    atr_pct = (atr / price) if price > 0 else 0.0

    # Gate 1: Minimum Volatility Floor
    if atr_pct < MIN_ATR_PCT:
        reason = f"ATR {atr_pct * 100:.2f}% below min {MIN_ATR_PCT * 100:.2f}%."
        return {
            "name": name,
            "symbol": symbol,
            "category": category,
            "decision": "WAIT (LOW VOLATILITY)",
            "is_signal": False,
            "price": price,
            "price_str": format_price(price),
            "trend_1h": trend_1h,
            "trend_15m": trend_15m,
            "adx": round(adx, 1),
            "rsi": round(rsi, 2),
            "reason": reason,
            "quant_note": f"Confluence evaluated for {name}.",
        }

    # Gate 2: ADX Trend Strength
    if adx <= ADX_MIN:
        reason = f"ADX {adx:.1f} below min {ADX_MIN:.0f} (weak/choppy trend)."
        return {
            "name": name,
            "symbol": symbol,
            "category": category,
            "decision": "WAIT (WEAK TREND)",
            "is_signal": False,
            "price": price,
            "price_str": format_price(price),
            "trend_1h": trend_1h,
            "trend_15m": trend_15m,
            "adx": round(adx, 1),
            "rsi": round(rsi, 2),
            "reason": reason,
            "quant_note": f"Confluence evaluated for {name}.",
        }

    # Gate 3: 1H + 15m Multi-Timeframe Alignment + RSI Momentum Bounds
    sl_dist = atr * 0.7
    if trend_1h == "Bullish" and trend_15m == "Bullish":
        if RSI_LONG_MIN <= rsi <= RSI_LONG_MAX:
            entry = price
            sl = entry - sl_dist
            tp1 = entry + (sl_dist * 1.5)
            tp2 = entry + (sl_dist * 2.5)
            tp3 = entry + (sl_dist * 3.5)
            reason = f"1H & 15m Bullish aligned, ADX {adx:.1f} > 22, RSI {rsi:.1f} in [52-70]."
            note = await asyncio.to_thread(
                generate_quant_note, name, "SIGNAL BUY", trend_1h, trend_15m, adx, rsi, reason
            )
            return {
                "name": name,
                "symbol": symbol,
                "category": category,
                "decision": "SIGNAL: BUY (LONG)",
                "is_signal": True,
                "direction": "BUY",
                "price": price,
                "price_str": format_price(price),
                "trend_1h": trend_1h,
                "trend_15m": trend_15m,
                "adx": round(adx, 1),
                "rsi": round(rsi, 2),
                "entry": format_price(entry),
                "sl": format_price(sl),
                "tp1": format_price(tp1),
                "tp2": format_price(tp2),
                "tp3": format_price(tp3),
                "reason": reason,
                "quant_note": note,
            }
        reason = f"1H & 15m Bullish, but RSI {rsi:.1f} outside [52-70] zone."
    elif trend_1h == "Bearish" and trend_15m == "Bearish":
        if RSI_SHORT_MIN <= rsi <= RSI_SHORT_MAX:
            entry = price
            sl = entry + sl_dist
            tp1 = entry - (sl_dist * 1.5)
            tp2 = entry - (sl_dist * 2.5)
            tp3 = entry - (sl_dist * 3.5)
            reason = f"1H & 15m Bearish aligned, ADX {adx:.1f} > 22, RSI {rsi:.1f} in [30-48]."
            note = await asyncio.to_thread(
                generate_quant_note, name, "SIGNAL SELL", trend_1h, trend_15m, adx, rsi, reason
            )
            return {
                "name": name,
                "symbol": symbol,
                "category": category,
                "decision": "SIGNAL: SELL (SHORT)",
                "is_signal": True,
                "direction": "SELL",
                "price": price,
                "price_str": format_price(price),
                "trend_1h": trend_1h,
                "trend_15m": trend_15m,
                "adx": round(adx, 1),
                "rsi": round(rsi, 2),
                "entry": format_price(entry),
                "sl": format_price(sl),
                "tp1": format_price(tp1),
                "tp2": format_price(tp2),
                "tp3": format_price(tp3),
                "reason": reason,
                "quant_note": note,
            }
        reason = f"1H & 15m Bearish, but RSI {rsi:.1f} outside [30-48] zone."
    else:
        reason = f"1H: {trend_1h}, 15m: {trend_15m}, ADX: {adx:.1f}, RSI: {rsi:.1f}."

    return {
        "name": name,
        "symbol": symbol,
        "category": category,
        "decision": "WAIT (NO CONFLUENCE)",
        "is_signal": False,
        "price": price,
        "price_str": format_price(price),
        "trend_1h": trend_1h,
        "trend_15m": trend_15m,
        "adx": round(adx, 1),
        "rsi": round(rsi, 2),
        "reason": reason,
        "quant_note": f"Confluence evaluated for {name}.",
    }


def format_telegram_alert(res: Dict[str, Any]) -> str:
    if res["is_signal"]:
        emoji = "🟢" if res["direction"] == "BUY" else "🔴"
        return (
            f"🚨 SIGNALPRO HIGH-CONFLUENCE DESK 🚨\n\n"
            f"📌 Asset: {res['name']} ({res['symbol']})\n"
            f"{emoji} Action: {res['decision']}\n"
            f"🧭 Trends: 1H {res['trend_1h']} | 15m {res['trend_15m']}\n"
            f"📊 Metrics: ADX {res['adx']} | RSI {res['rsi']}\n\n"
            f"🎯 Entry: {res['entry']}\n"
            f"🛑 Stop Loss: {res['sl']}\n"
            f"✅ TP1 (1.5R - Move SL to BE): {res['tp1']}\n"
            f"✅ TP2 (2.5R): {res['tp2']}\n"
            f"✅ TP3 (3.5R): {res['tp3']}\n\n"
            f"💬 Quant Note: {res['quant_note']}"
        )

    return (
        f"⏸️ SIGNALPRO FILTER UPDATE ⏸️\n\n"
        f"📌 Asset: {res['name']} ({res['symbol']})\n"
        f"🔹 Decision: {res['decision']}\n"
        f"🧭 Trends: 1H {res['trend_1h']} | 15m {res['trend_15m']}\n"
        f"💰 Price: {res['price_str']} | ADX: {res['adx']} | RSI: {res['rsi']}\n"
        f"🛑 Why No Signal: {res['reason']}\n"
        f"💬 Quant Note: {res['quant_note']}"
    )


async def autonomous_market_scanner(force_broadcast: bool = False) -> None:
    global LAST_SCAN_TIME
    logger.info(f"Running High-Confluence scan across {len(ASSETS)} instruments (force={force_broadcast})...")

    deriv_symbols = [a["symbol"] for a in ASSETS if a["source"] == "deriv"]
    deriv_cache = await fetch_all_deriv_candles(deriv_symbols, count=120)

    for asset in ASSETS:
        res = await evaluate_asset(asset, deriv_cache)
        LATEST_RESULTS[asset["symbol"]] = res

        if res["is_signal"] or force_broadcast:
            msg = format_telegram_alert(res)
            await asyncio.to_thread(send_telegram_message, msg)
            await asyncio.sleep(0.5)

    LAST_SCAN_TIME = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    logger.info(f"Scan completed at {LAST_SCAN_TIME}.")


# ---------------------------------------------------------------------------
# FastAPI Lifecycle & Routes
# ---------------------------------------------------------------------------
scheduler = AsyncIOScheduler()


@app.on_event("startup")
async def startup_event() -> None:
    scheduler.add_job(autonomous_market_scanner, "interval", minutes=15, kwargs={"force_broadcast": False})
    scheduler.start()
    logger.info("APScheduler started: scanning Gold, Bitcoin & Deriv Volatility Indices every 15 minutes.")
    asyncio.create_task(autonomous_market_scanner(force_broadcast=False))


@app.post("/ingest-deriv")
async def ingest_deriv(
    payload: DerivIngestPayload,
    background_tasks: BackgroundTasks,
    x_feed_secret: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    global LAST_RELAY_PUSH
    if FEED_SECRET and x_feed_secret != FEED_SECRET:
        raise HTTPException(status_code=401, detail="Invalid feed secret")

    for sym, tf_map in payload.candles_by_symbol.items():
        RELAY_CANDLE_CACHE[sym] = {
            "1h": tf_map.get("1h", []),
            "15m": tf_map.get("15m", []),
        }

    LAST_RELAY_PUSH = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    logger.info(f"Received Deriv relay candles for {len(payload.candles_by_symbol)} symbols at {LAST_RELAY_PUSH}.")
    background_tasks.add_task(autonomous_market_scanner, payload.force_broadcast)
    return {"status": "accepted", "symbols_cached": list(payload.candles_by_symbol.keys()), "pushed_at": LAST_RELAY_PUSH}


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    cards_html = ""
    for asset in ASSETS:
        sym = asset["symbol"]
        res = LATEST_RESULTS.get(sym)
        if not res:
            cards_html += f"""
            <div class="card">
                <div class="card-header">
                    <h2>{asset['name']} <span class="tag">{asset['category']}</span></h2>
                    <span class="badge wait">SCANNING...</span>
                </div>
                <p class="reason">Fetching initial market candles...</p>
            </div>
            """
            continue

        badge_class = "buy" if res.get("direction") == "BUY" else ("sell" if res.get("direction") == "SELL" else "wait")
        prefix = "$" if asset["source"] == "twelvedata" else ""

        trade_levels_html = ""
        if res["is_signal"]:
            trade_levels_html = f"""
            <div class="levels">
                <div><strong>Entry:</strong> {prefix}{res['entry']}</div>
                <div><strong>SL:</strong> {prefix}{res['sl']}</div>
                <div><strong>TP1 (BE):</strong> {prefix}{res['tp1']}</div>
                <div><strong>TP2:</strong> {prefix}{res['tp2']}</div>
                <div><strong>TP3:</strong> {prefix}{res['tp3']}</div>
            </div>
            """
        else:
            trade_levels_html = '<div class="status-line">Status: ⏸️ Standing Aside (R:R 1:0.0)</div>'

        cards_html += f"""
        <div class="card">
            <div class="card-header">
                <h2>{res['name']} <span class="tag">{res['symbol']} • {res['category']}</span></h2>
                <span class="badge {badge_class}">{res['decision']}</span>
            </div>
            <div class="price">{prefix}{res['price_str']}</div>
            <div class="metrics">1H: {res['trend_1h']} | 15m: {res['trend_15m']} | ADX: {res['adx']} | RSI: {res['rsi']}</div>
            {trade_levels_html}
            <div class="reason-box">Filter Reason: {res['reason']}</div>
            <div class="note">💬 <em>{res['quant_note']}</em></div>
        </div>
        """

    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
        <title>SignalPro High-Confluence Engine</title>
        <style>
            body {{
                background-color: #0b1120;
                color: #f8fafc;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                margin: 0;
                padding: 24px 16px;
                display: flex;
                flex-direction: column;
                align-items: center;
            }}
            .container {{ max-width: 680px; width: 100%; }}
            h1 {{ color: #38bdf8; text-align: center; margin-bottom: 6px; font-size: 1.65rem; }}
            .subtitle {{ text-align: center; color: #94a3b8; font-size: 0.9rem; margin-bottom: 20px; }}
            .btn {{
                display: block; width: 100%; background: #2563eb; color: #fff; text-align: center;
                padding: 14px; border-radius: 10px; text-decoration: none; font-weight: 600;
                margin-bottom: 22px; box-sizing: border-box;
            }}
            .btn:hover {{ background: #1d4ed8; }}
            .card {{
                background: #131c31; border: 1px solid #1e293b; border-radius: 12px;
                padding: 20px; margin-bottom: 16px;
            }}
            .card-header {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
            .card-header h2 {{ margin: 0; font-size: 1.2rem; }}
            .tag {{ font-size: 0.75rem; color: #94a3b8; font-weight: normal; }}
            .badge {{
                padding: 5px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 700; white-space: nowrap;
            }}
            .badge.wait {{ background: #334155; color: #e2e8f0; }}
            .badge.buy {{ background: #065f46; color: #6ee7b7; }}
            .badge.sell {{ background: #7f1d1d; color: #fca5a5; }}
            .price {{ font-size: 1.75rem; font-weight: 700; margin: 10px 0 6px; }}
            .metrics {{ color: #38bdf8; font-size: 0.88rem; margin-bottom: 10px; }}
            .status-line {{ color: #fbbf24; font-size: 0.9rem; margin-bottom: 10px; }}
            .levels {{
                display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px;
                background: #0f172a; padding: 10px; border-radius: 8px; margin-bottom: 10px; font-size: 0.88rem;
            }}
            .reason-box {{
                background: #0f172a; border: 1px solid #1e293b; padding: 10px 12px;
                border-radius: 8px; font-size: 0.85rem; color: #cbd5e1; margin-bottom: 10px;
            }}
            .note {{ font-size: 0.85rem; color: #94a3b8; }}
            .footer {{ text-align: center; color: #64748b; font-size: 0.8rem; margin-top: 12px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>⚡ SignalPro High-Confluence Engine</h1>
            <div class="subtitle">Gold • Bitcoin • Volatility 75, 100, 25 & 10 Indices (1H + 15m + ADX + RSI)</div>
            <a class="btn" href="/trigger-broadcast">🚀 Force Check & Broadcast Status</a>
            {cards_html}
            <div class="footer">Last Scan: {LAST_SCAN_TIME} | Last Deriv Relay Push: {LAST_RELAY_PUSH}</div>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html)


@app.get("/trigger-broadcast")
async def trigger_broadcast() -> HTMLResponse:
    logger.info("Manual broadcast triggered via web dashboard.")
    await autonomous_market_scanner(force_broadcast=True)
    return HTMLResponse(
        "<h3>✅ High-confluence scan completed across Gold, Bitcoin & Volatility Indices and sent to Telegram! "
        "<a href='/'>Back to Dashboard</a></h3>"
    )


@app.post("/telegram-webhook")
async def webhook(request: Request, background_tasks: BackgroundTasks) -> Dict[str, str]:
    data = await request.json()
    if "message" in data:
        text = data["message"].get("text", "")
        if text in ["/signal", "/status"]:
            logger.info(f"Webhook received command: {text}")
            background_tasks.add_task(autonomous_market_scanner, True)
    return {"status": "ok"}