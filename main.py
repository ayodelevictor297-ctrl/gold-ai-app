import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import websockets
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv-r25-engine")

app = FastAPI(title="SignalPro R_25 4H/1H/15m Sniper Desk")

# ==============================================================================
# CONFIGURATION & CREDENTIALS
# ==============================================================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
FEED_SECRET = os.getenv("FEED_SECRET", "").strip()

# Single Asset Focus: Volatility 25 Index (R_25) Only
ASSETS: List[Dict[str, str]] = [
    {"symbol": "R_25", "name": "Volatility 25 Index", "category": "Focused Steady-Trend"},
]

SIGNAL_MIN_SCORE = 75
ADX_MIN = 18.0
RSI_LONG_MIN, RSI_LONG_MAX = 45.0, 70.0
RSI_SHORT_MIN, RSI_SHORT_MAX = 30.0, 55.0
MAX_EMA20_STRETCH_ATR = 1.40
MIN_BODY_RATIO = 0.35
MIN_ATR_PCT = 0.0002

# Tight Micro-Structure Levels
TIGHT_SL_LOOKBACK = 4
TIGHT_SL_ATR_BUFFER = 0.30
MAX_SL_DISTANCE_ATR = 0.90
SNIPER_PULLBACK_WEIGHT = 0.40
SCAN_INTERVAL_SECONDS = 60

RELAY_CANDLE_CACHE: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
LAST_RELAY_PUSH_UTC: str = "Never"
LAST_SCAN_UTC: str = "Never"
LATEST_RESULTS: Dict[str, Dict[str, Any]] = {}
LAST_ALERTED_BAR: Dict[str, str] = {}
LAST_SIGNAL_SIDE: Dict[str, str] = {}


class DerivIngestPayload(BaseModel):
    candles_by_symbol: Dict[str, Dict[str, List[Dict[str, Any]]]]
    force_broadcast: bool = False


# ==============================================================================
# TECHNICAL INDICATORS
# ==============================================================================
def candles_to_df(raw_candles: List[Dict[str, Any]]) -> pd.DataFrame:
    if not raw_candles:
        return pd.DataFrame()
    df = pd.DataFrame(raw_candles)
    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            return pd.DataFrame()
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50.0)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr_smooth = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    df["plus_di"] = (
        100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth
    ).fillna(0.0)
    df["minus_di"] = (
        100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth
    ).fillna(0.0)
    dx = (100 * (df["plus_di"] - df["minus_di"]).abs() / (df["plus_di"] + df["minus_di"]).replace(0, np.nan)).fillna(0.0)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0.0)
    return df


def classify_trend(row: pd.Series, use_ema200: bool = False) -> str:
    close = float(row["close"])
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])

    bull_ok = close > ema20 and ema20 > ema50 and (close > ema200 if use_ema200 else True)
    bear_ok = close < ema20 and ema20 < ema50 and (close < ema200 if use_ema200 else True)

    if bull_ok:
        return "Bullish"
    if bear_ok:
        return "Bearish"
    return "Neutral"


def derive_4h_from_1h(df_1h: pd.DataFrame) -> pd.DataFrame:
    if len(df_1h) < 80:
        return pd.DataFrame()
    trimmed = df_1h.iloc[-(len(df_1h) // 4) * 4 :].reset_index(drop=True)
    groups = trimmed.index // 4
    return (
        trimmed.groupby(groups)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
        )
        .reset_index(drop=True)
    )


# ==============================================================================
# DERIV DIRECT + RELAY CACHE LOADER (1H + 15M -> DERIVES 4H)
# ==============================================================================
async def fetch_deriv_direct(count: int = 240) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    result: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        a["symbol"]: {"1h": [], "15m": []} for a in ASSETS
    }
    ws_url = "wss://api.derivws.com/trading/v1/options/ws/public"
    req_id = 1
    try:
        async with websockets.connect(ws_url, open_timeout=10, close_timeout=5) as ws:
            for asset in ASSETS:
                sym = asset["symbol"]
                for tf_label, granularity in [("1h", 3600), ("15m", 900)]:
                    payload = {
                        "ticks_history": sym,
                        "adjust_start_time": 1,
                        "count": count,
                        "end": "latest",
                        "granularity": granularity,
                        "style": "candles",
                        "req_id": req_id,
                    }
                    req_id += 1
                    await ws.send(json.dumps(payload))
                    raw = await asyncio.wait_for(ws.recv(), timeout=10)
                    data = json.loads(raw)
                    result[sym][tf_label] = data.get("candles", [])
                    await asyncio.sleep(0.08)
    except Exception as exc:
        logger.warning(f"Direct Deriv WS unavailable ({type(exc).__name__}); using relay cache.")
    return result


async def get_all_synthetic_candles() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    direct = await fetch_deriv_direct(count=240)
    combined: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for asset in ASSETS:
        sym = asset["symbol"]
        d_1h = direct.get(sym, {}).get("1h", [])
        d_15m = direct.get(sym, {}).get("15m", [])
        if len(d_1h) >= 80 and len(d_15m) >= 60:
            combined[sym] = {"1h": d_1h, "15m": d_15m}
        else:
            combined[sym] = RELAY_CANDLE_CACHE.get(sym, {"1h": [], "15m": []})
    return combined


# ==============================================================================
# 4H + 1H + 15M CONFLUENCE, REVERSAL GUARD & TIGHT SNIPER LEVELS
# ==============================================================================
def is_bullish_reversal_candle(df: pd.DataFrame) -> bool:
    if len(df) < 3:
        return False
    bar = df.iloc[-2]
    prev = df.iloc[-3]
    rng = max(float(bar["high"]) - float(bar["low"]), 1e-9)
    body = float(bar["close"]) - float(bar["open"])
    return body > 0 and (body / rng) >= 0.50 and float(bar["close"]) > float(prev["high"])


def is_bearish_reversal_candle(df: pd.DataFrame) -> bool:
    if len(df) < 3:
        return False
    bar = df.iloc[-2]
    prev = df.iloc[-3]
    rng = max(float(bar["high"]) - float(bar["low"]), 1e-9)
    body = float(bar["open"]) - float(bar["close"])
    return body > 0 and (body / rng) >= 0.50 and float(bar["close"]) < float(prev["low"])


def compute_conviction_score(
    trend_4h: str,
    trend_1h: str,
    trend_15m: str,
    adx: float,
    adx_rising: bool,
    rsi: float,
    pullback_ok: bool,
    strong_candle: bool,
) -> Tuple[int, str]:
    score = 0
    if trend_4h in ("Bullish", "Bearish") and trend_4h == trend_1h == trend_15m:
        score += 35
    elif trend_1h in ("Bullish", "Bearish") and trend_1h == trend_15m:
        score += 20

    if adx >= ADX_MIN:
        score += 15
    if adx_rising:
        score += 10
    if (trend_15m == "Bullish" and RSI_LONG_MIN <= rsi <= RSI_LONG_MAX) or (
        trend_15m == "Bearish" and RSI_SHORT_MIN <= rsi <= RSI_SHORT_MAX
    ):
        score += 15
    if pullback_ok:
        score += 15
    if strong_candle:
        score += 10

    final_score = min(score, 100)
    label = (
        "4H/1H/15M A+ (90-100)"
        if final_score >= 90
        else ("4H/1H/15M SOLID (75-89)" if final_score >= SIGNAL_MIN_SCORE else "WAIT (< 75)")
    )
    return final_score, label


def compute_sniper_buy_levels(
    price: float, ema20: float, atr: float, micro_window: pd.DataFrame, decimals: int
) -> Tuple[float, float, float, float, float]:
    value_pocket = min(price, ema20 + (0.20 * atr))
    sniper_entry = (price * (1.0 - SNIPER_PULLBACK_WEIGHT)) + (value_pocket * SNIPER_PULLBACK_WEIGHT)
    sniper_entry = min(sniper_entry, price)

    micro_low = float(micro_window["low"].min())
    max_tight_sl = sniper_entry - (MAX_SL_DISTANCE_ATR * atr)
    tight_sl = max(micro_low - (TIGHT_SL_ATR_BUFFER * atr), max_tight_sl)
    if tight_sl >= sniper_entry:
        tight_sl = sniper_entry - (0.60 * atr)

    risk = max(sniper_entry - tight_sl, 0.25 * atr)
    return (
        round(sniper_entry, decimals),
        round(tight_sl, decimals),
        round(sniper_entry + (1.5 * risk), decimals),
        round(sniper_entry + (2.5 * risk), decimals),
        round(sniper_entry + (3.5 * risk), decimals),
    )


def compute_sniper_sell_levels(
    price: float, ema20: float, atr: float, micro_window: pd.DataFrame, decimals: int
) -> Tuple[float, float, float, float, float]:
    value_pocket = max(price, ema20 - (0.20 * atr))
    sniper_entry = (price * (1.0 - SNIPER_PULLBACK_WEIGHT)) + (value_pocket * SNIPER_PULLBACK_WEIGHT)
    sniper_entry = max(sniper_entry, price)

    micro_high = float(micro_window["high"].max())
    max_tight_sl = sniper_entry + (MAX_SL_DISTANCE_ATR * atr)
    tight_sl = min(micro_high + (TIGHT_SL_ATR_BUFFER * atr), max_tight_sl)
    if tight_sl <= sniper_entry:
        tight_sl = sniper_entry + (0.60 * atr)

    risk = max(tight_sl - sniper_entry, 0.25 * atr)
    return (
        round(sniper_entry, decimals),
        round(tight_sl, decimals),
        round(sniper_entry - (1.5 * risk), decimals),
        round(sniper_entry - (2.5 * risk), decimals),
        round(sniper_entry - (3.5 * risk), decimals),
    )


def evaluate_asset(
    asset: Dict[str, str],
    candles_1h: List[Dict[str, Any]],
    candles_15m: List[Dict[str, Any]],
) -> Dict[str, Any]:
    sym = asset["symbol"]
    name = asset["name"]

    df_1h = candles_to_df(candles_1h)
    df_15m = candles_to_df(candles_15m)

    if len(df_1h) < 80 or len(df_15m) < 60:
        return {
            "symbol": sym,
            "name": name,
            "category": asset["category"],
            "decision": "WAIT (DATA ERROR)",
            "signal": None,
            "price": "N/A",
            "trend_4h": "N/A",
            "trend_1h": "N/A",
            "trend_15m": "N/A",
            "adx": 0.0,
            "rsi": 0.0,
            "score": 0,
            "grade": "NO DATA",
            "entry": None,
            "sl": None,
            "tp1": None,
            "tp2": None,
            "tp3": None,
            "rr": "1:0.0",
            "reason": "Awaiting Deriv candle feed (run deriv_relay.py).",
            "note": f"Awaiting clean 4H/1H/15m data for {name}.",
            "bar_id": "",
        }

    df_4h = derive_4h_from_1h(df_1h)
    df_4h = compute_indicators(df_4h)
    df_1h = compute_indicators(df_1h)
    df_15m = compute_indicators(df_15m)

    bar_4h = df_4h.iloc[-2]
    bar_1h = df_1h.iloc[-2]
    bar_15m = df_15m.iloc[-2]
    prev_15m = df_15m.iloc[-3]

    price = float(bar_15m["close"])
    open_15m = float(bar_15m["open"])
    high_15m = float(bar_15m["high"])
    low_15m = float(bar_15m["low"])
    ema20_15m = float(bar_15m["ema20"])

    adx = float(bar_15m["adx"])
    prev_adx = float(prev_15m["adx"])
    adx_rising = adx >= prev_adx
    plus_di = float(bar_15m["plus_di"])
    minus_di = float(bar_15m["minus_di"])
    rsi = float(bar_15m["rsi"])
    atr = float(bar_15m["atr"])
    atr_pct = (atr / price) if price > 0 else 0.0

    trend_4h = classify_trend(bar_4h, use_ema200=False)
    trend_1h = classify_trend(bar_1h, use_ema200=len(df_1h) >= 200)
    trend_15m = classify_trend(bar_15m, use_ema200=False)

    candle_range = max(high_15m - low_15m, 1e-9)
    body_ratio = abs(price - open_15m) / candle_range

    recent_lows = df_15m.iloc[-6:-1]["low"].min()
    recent_highs = df_15m.iloc[-6:-1]["high"].max()
    stretch_atr = abs(price - ema20_15m) / max(atr, 1e-9)

    bull_pullback_ok = (recent_lows <= ema20_15m + (0.85 * atr)) and (stretch_atr <= MAX_EMA20_STRETCH_ATR)
    bear_pullback_ok = (recent_highs >= ema20_15m - (0.85 * atr)) and (stretch_atr <= MAX_EMA20_STRETCH_ATR)
    pullback_ok = bull_pullback_ok if trend_15m == "Bullish" else (bear_pullback_ok if trend_15m == "Bearish" else False)

    bull_candle_ok = (price > open_15m) and (body_ratio >= MIN_BODY_RATIO)
    bear_candle_ok = (price < open_15m) and (body_ratio >= MIN_BODY_RATIO)
    strong_candle = bull_candle_ok if trend_15m == "Bullish" else (bear_candle_ok if trend_15m == "Bearish" else False)

    score, grade = compute_conviction_score(
        trend_4h, trend_1h, trend_15m, adx, adx_rising, rsi, pullback_ok, strong_candle
    )

    bar_epoch = str(bar_15m.get("epoch", len(df_15m)))
    decimals = 4 if price < 1000 else 2

    base = {
        "symbol": sym,
        "name": name,
        "category": asset["category"],
        "price": f"{price:,.4f}" if price < 1000 else f"{price:,.2f}",
        "trend_4h": trend_4h,
        "trend_1h": trend_1h,
        "trend_15m": trend_15m,
        "adx": round(adx, 1),
        "rsi": round(rsi, 2),
        "score": score,
        "grade": grade,
        "entry": None,
        "sl": None,
        "tp1": None,
        "tp2": None,
        "tp3": None,
        "rr": "1:2.5",
        "bar_id": bar_epoch,
    }

    if atr_pct < MIN_ATR_PCT:
        return {
            **base,
            "decision": "WAIT (LOW VOLATILITY)",
            "signal": None,
            "rr": "1:0.0",
            "reason": f"ATR {atr_pct*100:.2f}% below min {MIN_ATR_PCT*100:.2f}%.",
            "note": f"Quiet market on {name}. Standing aside.",
        }

    aligned_bull = (trend_4h == "Bullish" and trend_1h == "Bullish" and trend_15m == "Bullish") and (plus_di >= minus_di)
    aligned_bear = (trend_4h == "Bearish" and trend_1h == "Bearish" and trend_15m == "Bearish") and (minus_di >= plus_di)

    if aligned_bear and is_bullish_reversal_candle(df_15m):
        return {
            **base,
            "decision": "WAIT (REVERSAL GUARD)",
            "signal": None,
            "rr": "1:0.0",
            "reason": "Blocked SELL — strong bullish reversal candle closed on 15m.",
            "note": f"Reversal guard blocked a counter-bounce sell on {name}.",
        }

    if aligned_bull and is_bearish_reversal_candle(df_15m):
        return {
            **base,
            "decision": "WAIT (REVERSAL GUARD)",
            "signal": None,
            "rr": "1:0.0",
            "reason": "Blocked BUY — strong bearish reversal candle closed on 15m.",
            "note": f"Reversal guard blocked a counter-drop buy on {name}.",
        }

    micro_window = df_15m.iloc[-(TIGHT_SL_LOOKBACK + 1) : -1]

    if score >= SIGNAL_MIN_SCORE and (aligned_bull or aligned_bear):
        if aligned_bull:
            entry_px, sl_px, tp1_px, tp2_px, tp3_px = compute_sniper_buy_levels(
                price, ema20_15m, atr, micro_window, decimals
            )
            return {
                **base,
                "decision": f"SNIPER BUY ({score}/100)",
                "signal": "BUY",
                "entry": entry_px,
                "sl": sl_px,
                "tp1": tp1_px,
                "tp2": tp2_px,
                "tp3": tp3_px,
                "reason": f"4H+1H+15m Bullish | Score {score}/100 | Tight SL | ADX {adx:.1f} | RSI {rsi:.1f}",
                "note": f"R_25 BUY ({score}/100) aligned across 4H, 1H, and 15m — watch live price movement to confirm before entering.",
            }
        else:
            entry_px, sl_px, tp1_px, tp2_px, tp3_px = compute_sniper_sell_levels(
                price, ema20_15m, atr, micro_window, decimals
            )
            return {
                **base,
                "decision": f"SNIPER SELL ({score}/100)",
                "signal": "SELL",
                "entry": entry_px,
                "sl": sl_px,
                "tp1": tp1_px,
                "tp2": tp2_px,
                "tp3": tp3_px,
                "reason": f"4H+1H+15m Bearish | Score {score}/100 | Tight SL | ADX {adx:.1f} | RSI {rsi:.1f}",
                "note": f"R_25 SELL ({score}/100) aligned across 4H, 1H, and 15m — watch live price movement to confirm before entering.",
            }

    return {
        **base,
        "decision": f"WAIT ({score}/{SIGNAL_MIN_SCORE} MIN)",
        "signal": None,
        "rr": "1:0.0",
        "reason": f"Score {score}/100 (needs {SIGNAL_MIN_SCORE}) | 4H:{trend_4h} | 1H:{trend_1h} | 15m:{trend_15m} | ADX:{adx:.1f}",
        "note": f"Waiting for 4H + 1H + 15m alignment and score >= {SIGNAL_MIN_SCORE} on {name}.",
    }


# ==============================================================================
# TELEGRAM MESSAGING & ENDPOINTS
# ==============================================================================
def send_telegram_message(text: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text},
            timeout=10,
        )
    except Exception as exc:
        logger.warning(f"Telegram send error: {exc}")


def format_telegram_card(res: Dict[str, Any]) -> str:
    if res.get("signal"):
        emoji = "🟢" if res["signal"] == "BUY" else "🔴"
        return (
            f"🎯 SIGNALPRO R_25 SNIPER SIGNAL ({res['score']}/100) 🎯\n\n"
            f"{emoji} {res['decision']}\n"
            f"📌 Asset: {res['name']} ({res['symbol']})\n"
            f"🏆 Score: {res['score']}/100 ({res['grade']})\n"
            f"🧭 Trends: 4H {res['trend_4h']} | 1H {res['trend_1h']} | 15m {res['trend_15m']}\n"
            f"📊 ADX: {res['adx']} | RSI: {res['rsi']} | Price: {res['price']}\n\n"
            f"🎯 Sniper Entry: {res['entry']}\n"
            f"🛑 Tight Stop Loss: {res['sl']}\n"
            f"✅ TP1 (1.5R — Move SL to BE): {res['tp1']}\n"
            f"✅ TP2 (2.5R): {res['tp2']}\n"
            f"✅ TP3 (3.5R): {res['tp3']}\n\n"
            f"👀 Trader Check: {res['note']}"
        )
    return (
        f"⏸️ SIGNALPRO R_25 STATUS UPDATE ⏸️\n\n"
        f"📌 Asset: {res['name']} ({res['symbol']})\n"
        f"🏆 Score: {res['score']}/100 ({res['grade']})\n"
        f"🔹 Decision: {res['decision']}\n"
        f"🧭 Trends: 4H {res['trend_4h']} | 1H {res['trend_1h']} | 15m {res['trend_15m']}\n"
        f"💰 Price: {res['price']} | ADX: {res['adx']} | RSI: {res['rsi']}\n"
        f"🛑 Status Reason: {res['reason']}\n"
        f"💬 Quant Note: {res['note']}"
    )


async def run_market_scan(force_broadcast: bool = False) -> Dict[str, Dict[str, Any]]:
    global LAST_SCAN_UTC, LATEST_RESULTS
    all_candles = await get_all_synthetic_candles()
    updated: Dict[str, Dict[str, Any]] = {}

    for asset in ASSETS:
        sym = asset["symbol"]
        tf_data = all_candles.get(sym, {"1h": [], "15m": []})
        res = evaluate_asset(asset, tf_data.get("1h", []), tf_data.get("15m", []))
        updated[sym] = res

        sig = res.get("signal")
        alert_key = f"{sig}_{res['bar_id']}"
        if sig and LAST_ALERTED_BAR.get(sym) != alert_key:
            LAST_ALERTED_BAR[sym] = alert_key
            LAST_SIGNAL_SIDE[sym] = sig
            send_telegram_message(format_telegram_card(res))
        elif force_broadcast:
            send_telegram_message(format_telegram_card(res))

    LATEST_RESULTS = updated
    LAST_SCAN_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return updated


async def background_scanner_loop() -> None:
    await asyncio.sleep(2)
    while True:
        try:
            await run_market_scan(force_broadcast=False)
        except Exception as exc:
            logger.error(f"Scanner loop error: {exc}")
        await asyncio.sleep(SCAN_INTERVAL_SECONDS)


@app.on_event("startup")
async def on_startup() -> None:
    asyncio.create_task(background_scanner_loop())


@app.post("/ingest-deriv")
async def ingest_deriv(
    payload: DerivIngestPayload,
    x_feed_secret: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    global LAST_RELAY_PUSH_UTC
    if FEED_SECRET and x_feed_secret != FEED_SECRET:
        raise HTTPException(status_code=401, detail="Invalid feed secret")

    cached_syms: List[str] = []
    for sym, tf_map in payload.candles_by_symbol.items():
        if sym == "R_25" and (tf_map.get("1h") or tf_map.get("15m")):
            RELAY_CANDLE_CACHE[sym] = {
                "1h": tf_map.get("1h", []),
                "15m": tf_map.get("15m", []),
            }
            cached_syms.append(sym)

    LAST_RELAY_PUSH_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    await run_market_scan(force_broadcast=payload.force_broadcast)
    return {
        "status": "accepted",
        "symbols_cached": cached_syms,
        "pushed_at": LAST_RELAY_PUSH_UTC,
    }


@app.get("/trigger-broadcast")
async def trigger_broadcast() -> Dict[str, Any]:
    results = await run_market_scan(force_broadcast=True)
    return {"status": "broadcast_sent", "scanned_at": LAST_SCAN_UTC, "assets": list(results.keys())}


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    cards_html = ""
    for asset in ASSETS:
        sym = asset["symbol"]
        res = LATEST_RESULTS.get(
            sym,
            {
                "name": asset["name"],
                "symbol": sym,
                "category": asset["category"],
                "decision": "WAIT (LOADING)",
                "signal": None,
                "price": "N/A",
                "trend_4h": "N/A",
                "trend_1h": "N/A",
                "trend_15m": "N/A",
                "adx": 0.0,
                "rsi": 0.0,
                "score": 0,
                "grade": "LOADING",
                "rr": "1:0.0",
                "reason": "Initializing R_25 4H/1H/15m scanner...",
                "note": "Please refresh in a few seconds.",
            },
        )
        badge_bg = "#14532d" if res["signal"] == "BUY" else ("#7f1d1d" if res["signal"] == "SELL" else "#1e293b")
        badge_border = "#22c55e" if res["signal"] == "BUY" else ("#ef4444" if res["signal"] == "SELL" else "#475569")
        score_color = "#22c55e" if res["score"] >= 85 else ("#facc15" if res["score"] >= 75 else "#94a3b8")

        levels_html = ""
        if res.get("signal"):
            levels_html = f"""
            <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin:12px 0;padding:10px;background:#0f172a;border-radius:8px;border:1px solid {badge_border};font-size:13px;">
                <div><strong>🎯 Sniper Entry:</strong> {res['entry']}</div>
                <div><strong>🛑 Tight SL:</strong> {res['sl']}</div>
                <div><strong>✅ TP1 (1.5R):</strong> {res['tp1']}</div>
                <div><strong>✅ TP2 (2.5R):</strong> {res['tp2']}</div>
                <div style="grid-column:span 2;"><strong>✅ TP3 (3.5R):</strong> {res['tp3']}</div>
            </div>
            """

        cards_html += f"""
        <div style="background:#111827;border:1px solid #1f2937;border-radius:12px;padding:20px;margin-bottom:16px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <span style="font-size:20px;font-weight:700;color:#f8fafc;">{res['name']}</span>
                    <span style="font-size:12px;color:#94a3b8;margin-left:6px;">{res['symbol']} • {res['category']}</span>
                </div>
                <span style="background:{badge_bg};border:1px solid {badge_border};color:#e2e8f0;padding:4px 10px;border-radius:6px;font-size:11px;font-weight:700;">
                    {res['decision']}
                </span>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:baseline;margin:10px 0 6px 0;">
                <div style="font-size:32px;font-weight:800;color:#ffffff;">{res['price']}</div>
                <div style="font-size:14px;font-weight:700;color:{score_color};background:#0f172a;padding:4px 10px;border-radius:6px;border:1px solid #1e293b;">
                    Score: {res['score']}/100 ({res['grade']})
                </div>
            </div>
            <div style="color:#38bdf8;font-size:13px;margin-bottom:8px;">
                4H: {res['trend_4h']} | 1H: {res['trend_1h']} | 15m: {res['trend_15m']} | ADX: {res['adx']} | RSI: {res['rsi']}
            </div>
            <div style="color:#facc15;font-size:13px;margin-bottom:10px;">
                Status: {'🎯 R_25 4H/1H/15m Signal Active — Confirm Live Flow Before Entry' if res.get('signal') else '⏸️ Waiting for Clean 4H/1H/15m Setup'} (R:R {res['rr']})
            </div>
            {levels_html}
            <div style="background:#0b1120;border:1px solid #1e293b;border-radius:8px;padding:10px;color:#cbd5e1;font-size:13px;">
                Filter Reason: {res['reason']}
            </div>
            <div style="color:#94a3b8;font-size:12px;font-style:italic;margin-top:8px;">
                💬 {res['note']}
            </div>
        </div>
        """

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>SignalPro R_25 4H/1H/15m Desk</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
    </head>
    <body style="background:#090d16;color:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:0;padding:24px;">
        <div style="max-width:740px;margin:0 auto;">
            <div style="text-align:center;margin-bottom:20px;">
                <h1 style="color:#38bdf8;margin:0 0 6px 0;font-size:24px;">🎯 SignalPro R_25 4H/1H/15m Desk</h1>
                <div style="color:#94a3b8;font-size:13px;">R_25 Only • 4H + 1H + 15m Alignment • Tight SL • Reversal Guard</div>
            </div>
            <a href="/trigger-broadcast" style="display:block;text-align:center;background:#2563eb;color:#ffffff;text-decoration:none;font-weight:700;padding:14px;border-radius:10px;margin-bottom:20px;">
                🚀 Force Check & Broadcast R_25 Status
            </a>
            {cards_html}
            <div style="text-align:center;color:#64748b;font-size:12px;margin-top:16px;">
                Last Scan: {LAST_SCAN_UTC} | Last Deriv Relay Push: {LAST_RELAY_PUSH_UTC}
            </div>
        </div>
    </body>
    </html>
    """