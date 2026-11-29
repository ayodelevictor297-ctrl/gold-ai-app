import asyncio
import logging
import os
from datetime import datetime

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import HTMLResponse
from openai import OpenAI
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("QuantEngine")

app = FastAPI(title="Quant Engine Pro - Gold & Bitcoin")

ACTIVE_SIGNALS = {}
LAST_BROADCAST_SIG = {}

# Strictly Gold and Bitcoin
TRACKED_ASSETS = [
    {"symbol": "XAU/USD", "name": "Gold", "fallback_price": 4039.00, "min_atr_pct": 0.08},
    {"symbol": "BTC/USD", "name": "Bitcoin", "fallback_price": 79296.00, "min_atr_pct": 0.15},
]


def send_telegram_alert(message: str, chat_id: str | None = None):
    token = os.getenv("TELEGRAM_BOT_TOKEN") or ""
    target_chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID") or ""
    if not token or not target_chat_id:
        logger.warning("Telegram token or chat ID missing. Alert skipped.")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": target_chat_id,
        "text": message,
        "parse_mode": "Markdown",
    }
    try:
        response = requests.post(url, json=payload, timeout=10)
        if response.status_code == 200:
            logger.info("Telegram alert dispatched successfully.")
        else:
            logger.error(
                f"Telegram API failed with status {response.status_code}: {response.text}"
            )
    except Exception as e:
        logger.error(f"Telegram alert exception: {e}")


def get_ai_insight(asset_name, current_price, rsi_val, adx_val, trend_15m, trend_1h, action):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            f"Filter check for {asset_name} at ${current_price:,.2f} "
            f"(1H: {trend_1h}, 15m: {trend_15m}, ADX: {adx_val:.1f}, RSI: {rsi_val:.1f})."
        )

    try:
        client = OpenAI(api_key=api_key)
        prompt = (
            f"You are a disciplined prop-firm quant risk analyst. Give a sharp, "
            f"1-sentence market confirmation note for {asset_name} at ${current_price:,.2f}. "
            f"1H Trend: {trend_1h}, 15m Trend: {trend_15m}, ADX(14): {adx_val:.1f}, "
            f"RSI(14): {rsi_val:.1f}, Decision: {action}."
        )
        res = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=65,
        )
        content = res.choices[0].message.content
        return content.strip() if content else f"Confluence evaluated for {asset_name}."
    except Exception as e:
        logger.warning(f"OpenAI API error for {asset_name}: {e}")
        return f"Confluence evaluated for {asset_name}."


def compute_adx(df: pd.DataFrame, period: int = 14) -> float:
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)

    atr_series = tr.rolling(period).mean()
    plus_di = 100.0 * (plus_dm.rolling(period).mean() / atr_series.replace(0, pd.NA))
    minus_di = 100.0 * (minus_dm.rolling(period).mean() / atr_series.replace(0, pd.NA))

    di_sum = (plus_di + minus_di).replace(0, pd.NA)
    dx = ((plus_di - minus_di).abs() / di_sum) * 100.0
    adx_val = dx.rolling(period).mean().iloc[-1]

    if pd.isna(adx_val):
        return 0.0
    return float(adx_val)


def fetch_timeframe_metrics(symbol: str, interval: str, fallback_price: float):
    api_key = os.getenv("TWELVE_DATA_API_KEY")
    if not api_key:
        logger.warning(f"TWELVE_DATA_API_KEY missing for {symbol} ({interval}).")
        return None

    try:
        url = (
            f"https://api.twelvedata.com/time_series"
            f"?symbol={symbol}&interval={interval}&outputsize=45&apikey={api_key}"
        )
        res = requests.get(url, timeout=10).json()
        if res.get("status") == "error" or "values" not in res:
            logger.warning(
                f"Twelve Data notice for {symbol} ({interval}): {res.get('message', 'no values')}"
            )
            return None

        values = res.get("values", [])
        if len(values) < 30:
            logger.warning(f"Insufficient candles ({len(values)}) for {symbol} ({interval}).")
            return None

        df = pd.DataFrame(values).iloc[::-1].reset_index(drop=True)
        for col in ["close", "high", "low"]:
            df[col] = df[col].astype(float)

        current_price = float(df["close"].iloc[-1])
        ema_fast = float(df["close"].ewm(span=9, adjust=False).mean().iloc[-1])
        ema_slow = float(df["close"].ewm(span=21, adjust=False).mean().iloc[-1])

        if ema_fast > ema_slow and current_price > ema_slow:
            trend = "Bullish"
        elif ema_fast < ema_slow and current_price < ema_slow:
            trend = "Bearish"
        else:
            trend = "Neutral"

        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean().iloc[-1]
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().iloc[-1]
        if pd.isna(loss) or loss == 0:
            rsi = 50.0
        else:
            rs = gain / loss
            rsi = float(100.0 - (100.0 / (1.0 + rs)))

        tr = pd.concat(
            [
                df["high"] - df["low"],
                (df["high"] - df["close"].shift()).abs(),
                (df["low"] - df["close"].shift()).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])
        if pd.isna(atr) or atr <= 0:
            atr = fallback_price * 0.003

        adx = compute_adx(df, period=14)

        return {
            "price": current_price,
            "rsi": rsi,
            "adx": adx,
            "trend": trend,
            "atr": atr,
        }
    except Exception as e:
        logger.error(f"Twelve Data error ({symbol}, {interval}): {e}")
        return None


def evaluate_signal(asset):
    symbol = asset["symbol"]
    name = asset["name"]
    fallback_price = asset["fallback_price"]
    min_atr_pct = asset["min_atr_pct"]

    m15 = fetch_timeframe_metrics(symbol, "15min", fallback_price)
    m1h = fetch_timeframe_metrics(symbol, "1h", fallback_price)

    if not m15 or not m1h:
        price = m15["price"] if m15 else fallback_price
        rsi = m15["rsi"] if m15 else 50.0
        adx = m15["adx"] if m15 else 0.0
        atr = m15["atr"] if m15 else (price * 0.003)
        trend_15m = m15["trend"] if m15 else "Neutral"
        trend_1h = m1h["trend"] if m1h else "Neutral"
        action = "WAIT (NO DATA)"
        reason = "Live 15m/1H feed unavailable or rate-limited; standing aside."
    else:
        price = m15["price"]
        rsi = m15["rsi"]
        adx = m15["adx"]
        atr = m15["atr"]
        trend_15m = m15["trend"]
        trend_1h = m1h["trend"]
        atr_pct = (atr / price) * 100 if price > 0 else 0.0

        # Strict 4-Part Confluence Gate
        if atr_pct < min_atr_pct:
            action = "WAIT (LOW VOLATILITY)"
            reason = f"ATR {atr_pct:.2f}% below min {min_atr_pct:.2f}%."
        elif adx < 22.0:
            action = "WAIT (RANGING / WEAK ADX)"
            reason = f"ADX {adx:.1f} below 22.0 trend threshold."
        elif trend_1h == "Bullish" and trend_15m == "Bullish" and 52.0 <= rsi <= 70.0:
            action = "BUY (HIGH CONFLUENCE)"
            reason = f"1H+15m Bullish | ADX {adx:.1f} | RSI {rsi:.1f}."
        elif trend_1h == "Bearish" and trend_15m == "Bearish" and 30.0 <= rsi <= 48.0:
            action = "SELL (HIGH CONFLUENCE)"
            reason = f"1H+15m Bearish | ADX {adx:.1f} | RSI {rsi:.1f}."
        else:
            action = "WAIT (NO CONFLUENCE)"
            reason = f"1H: {trend_1h}, 15m: {trend_15m}, ADX: {adx:.1f}, RSI: {rsi:.1f}."

    is_trade_signal = action.startswith("BUY") or action.startswith("SELL")
    is_buy = action.startswith("BUY")

    if is_trade_signal:
        sl = round(price - (atr * 0.7), 2) if is_buy else round(price + (atr * 0.7), 2)
        tp1 = round(price + (atr * 1.2), 2) if is_buy else round(price - (atr * 1.2), 2)
        tp2 = round(price + (atr * 2.2), 2) if is_buy else round(price - (atr * 2.2), 2)
        tp3 = round(price + (atr * 3.5), 2) if is_buy else round(price - (atr * 3.5), 2)

        sl_dist = round(abs(price - sl), 2)
        tp1_dist = round(abs(tp1 - price), 2)
        tp2_dist = round(abs(tp2 - price), 2)
        tp3_dist = round(abs(tp3 - price), 2)
        rr_ratio = round(tp1_dist / sl_dist, 1) if sl_dist > 0 else 1.7

        status_tag = "🟢 High-Confluence Active"
        sl_label = f"${sl:,.2f} (-{sl_dist})"

        if symbol in ACTIVE_SIGNALS:
            prev = ACTIVE_SIGNALS[symbol]
            if prev.get("tp1") and (
                (is_buy and price >= prev["tp1"]) or (not is_buy and price <= prev["tp1"])
            ):
                status_tag = "🎯 TP1 Hit (SL -> BE)"
                sl_label = f"BE (${price:,.2f})"
            if prev.get("tp2") and (
                (is_buy and price >= prev["tp2"]) or (not is_buy and price <= prev["tp2"])
            ):
                status_tag = "🎯 TP2 Hit • Runner"
                sl_label = f"BE (${prev['tp1']:,.2f})"
            if prev.get("tp3") and (
                (is_buy and price >= prev["tp3"]) or (not is_buy and price <= prev["tp3"])
            ):
                status_tag = "🏆 TP3 Target Reached"
    else:
        sl = tp1 = tp2 = tp3 = None
        sl_dist = tp1_dist = tp2_dist = tp3_dist = 0.0
        rr_ratio = 0.0
        status_tag = "⏸️ Standing Aside"
        sl_label = "N/A (No Trade)"

    ai_text = get_ai_insight(name, price, rsi, adx, trend_15m, trend_1h, action)

    signal_data = {
        "asset": name,
        "symbol": symbol,
        "price": price,
        "action": action,
        "reason": reason,
        "is_trade_signal": is_trade_signal,
        "status": status_tag,
        "trend_15m": trend_15m,
        "trend_1h": trend_1h,
        "sl": sl,
        "sl_label": sl_label,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "sl_dist": sl_dist,
        "tp1_dist": tp1_dist,
        "tp2_dist": tp2_dist,
        "tp3_dist": tp3_dist,
        "rr_ratio": rr_ratio,
        "rsi": round(rsi, 2),
        "adx": round(adx, 1),
        "insight": ai_text,
    }

    ACTIVE_SIGNALS[symbol] = signal_data
    return signal_data


def should_broadcast(data: dict, force: bool = False) -> bool:
    if force:
        return True
    if not data["is_trade_signal"]:
        return False

    symbol = data["symbol"]
    prev = LAST_BROADCAST_SIG.get(symbol)
    if not prev:
        return True

    direction_changed = prev["action"] != data["action"]
    moved_enough = abs(data["price"] - prev["price"]) >= (
        data["sl_dist"] * 0.7 if data["sl_dist"] else 0
    )
    return direction_changed or moved_enough


def format_telegram_message(data: dict) -> str:
    if data["is_trade_signal"]:
        return (
            f"⚡ *SIGNALPRO HIGH-CONFLUENCE DESK* ⚡\n\n"
            f"📌 *Asset:* {data['asset']}\n"
            f"🔹 *Action:* {data['action']} | *Status:* {data['status']}\n"
            f"🧭 *Trends:* 1H `{data['trend_1h']}` | 15m `{data['trend_15m']}`\n"
            f"💰 *Entry Price:* ${data['price']:,.2f}\n"
            f"⚖️ *Risk/Reward (TP1):* 1:{data['rr_ratio']}\n\n"
            f"🛡️ *Stop Loss (SL):* {data['sl_label']}\n"
            f"🎯 *Take Profit 1:* ${data['tp1']:,.2f} (+{data['tp1_dist']})\n"
            f"🎯 *Take Profit 2:* ${data['tp2']:,.2f} (+{data['tp2_dist']})\n"
            f"🎯 *Take Profit 3:* ${data['tp3']:,.2f} (+{data['tp3_dist']})\n\n"
            f"📈 *ADX:* {data['adx']} | *RSI (14):* {data['rsi']}\n"
            f"🛑 *Gate:* {data['reason']}\n"
            f"💬 *Quant Note:* {data['insight']}\n\n"
            f"──────────────────────\n"
            f"⚠️ *Risk Discipline:* Demo/Live risk <= 1%–1.5% per setup."
        )

    return (
        f"⏸️ *SIGNALPRO FILTER UPDATE* ⏸️\n\n"
        f"📌 *Asset:* {data['asset']}\n"
        f"🔹 *Decision:* {data['action']}\n"
        f"🧭 *Trends:* 1H `{data['trend_1h']}` | 15m `{data['trend_15m']}`\n"
        f"💰 *Price:* ${data['price']:,.2f} | *ADX:* {data['adx']} | *RSI:* {data['rsi']}\n"
        f"🛑 *Why No Signal:* {data['reason']}\n"
        f"💬 *Quant Note:* {data['insight']}"
    )


async def autonomous_market_scanner(force_broadcast: bool = False):
    scan_start = datetime.now()
    logger.info(
        f"--- Starting High-Confluence Scan at {scan_start.strftime('%Y-%m-%d %H:%M:%S')} ---"
    )

    try:
        sent_count = 0
        for asset in TRACKED_ASSETS:
            data = evaluate_signal(asset)
            if should_broadcast(data, force=force_broadcast):
                send_telegram_alert(format_telegram_message(data))
                LAST_BROADCAST_SIG[asset["symbol"]] = {
                    "action": data["action"],
                    "price": data["price"],
                }
                sent_count += 1
                logger.info(f"Broadcasted {data['asset']}: {data['action']}")
            else:
                logger.info(
                    f"Skipped broadcast for {data['asset']}: {data['action']} ({data['reason']})"
                )
            await asyncio.sleep(3)

        logger.info(f"--- Scan Completed. Alerts sent: {sent_count} ---")
    except Exception as e:
        logger.error(f"CRITICAL ERROR in autonomous_market_scanner: {e}")


@app.on_event("startup")
def init_scheduler():
    scheduler = AsyncIOScheduler()
    scheduler.add_job(autonomous_market_scanner, "interval", minutes=15)
    scheduler.start()
    logger.info("APScheduler started: scanning Gold & Bitcoin every 15 minutes.")


@app.get("/", response_class=HTMLResponse)
def dashboard():
    cards = ""
    for asset in TRACKED_ASSETS:
        data = evaluate_signal(asset)
        if data["action"].startswith("BUY"):
            badge_color = "#22c55e"
        elif data["action"].startswith("SELL"):
            badge_color = "#ef4444"
        else:
            badge_color = "#64748b"

        levels_html = (
            f"""
            <div style="display:grid; grid-template-columns:1fr 1fr; background:#0f172a; padding:8px; border-radius:6px; text-align:center; font-size:11px; gap:4px; margin-bottom:6px;">
                <div><span>SL: {data['sl_label']}</span></div>
                <div><span>TP1 (+{data['tp1_dist']}): ${data['tp1']:,.2f}</span></div>
                <div><span>TP2 (+{data['tp2_dist']}): ${data['tp2']:,.2f}</span></div>
                <div><span>TP3 (+{data['tp3_dist']}): ${data['tp3']:,.2f}</span></div>
            </div>
            """
            if data["is_trade_signal"]
            else f"""
            <div style="background:#0f172a; padding:8px; border-radius:6px; font-size:11px; color:#94a3b8; margin-bottom:6px;">
                <strong>Filter Reason:</strong> {data['reason']}
            </div>
            """
        )

        cards += f"""
            <div style="background:#1e293b; border-radius:12px; padding:16px; margin-bottom:12px; border:1px solid #334155; color:#fff;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0;">{data['asset']}</h3>
                    <span style="background:{badge_color}; padding:4px 8px; border-radius:6px; font-size:11px; font-weight:bold;">{data['action']}</span>
                </div>
                <div style="font-size:22px; font-weight:bold; margin:8px 0;">${data['price']:,.2f}</div>
                <div style="font-size:12px; color:#38bdf8; margin-bottom:4px;">1H: {data['trend_1h']} | 15m: {data['trend_15m']} | ADX: {data['adx']} | RSI: {data['rsi']}</div>
                <div style="font-size:12px; color:#fbbf24; margin-bottom:8px;">Status: {data['status']} (R:R 1:{data['rr_ratio']})</div>
                {levels_html}
                <p style="font-size:12px; color:#cbd5e1; font-style:italic; margin-top:6px;">💬 {data['insight']}</p>
            </div>
            """

    return HTMLResponse(content=f"""
    <html>
        <body style="background:#0f172a; font-family:sans-serif; max-width:500px; margin:auto; padding:20px;">
            <h1 style="color:#38bdf8; text-align:center; font-size:22px;">⚡ SignalPro High-Confluence Engine</h1>
            <p style="color:#94a3b8; text-align:center; font-size:13px;">Gold & Bitcoin • 1H + 15m + ADX + RSI Gate</p>
            <a href="/trigger-broadcast" style="display:block; background:#2563eb; color:#fff; text-align:center; padding:12px; border-radius:8px; text-decoration:none; font-weight:bold; margin:20px 0;">🚀 Force Check & Broadcast Status</a>
            {cards}
        </body>
    </html>
    """)


@app.get("/trigger-broadcast")
async def trigger_broadcast():
    logger.info("Manual broadcast triggered via web dashboard.")
    await autonomous_market_scanner(force_broadcast=True)
    return HTMLResponse(
        "<h3>✅ High-confluence scan completed and sent to Telegram! <a href='/'>Back</a></h3>"
    )


@app.post("/telegram-webhook")
async def webhook(request: Request, background_tasks: BackgroundTasks):
    data = await request.json()
    if "message" in data:
        text = data["message"].get("text", "")
        if text in ["/signal", "/status"]:
            logger.info(f"Webhook received command: {text}")
            background_tasks.add_task(autonomous_market_scanner, True)
    return {"status": "ok"}