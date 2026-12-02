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
logger = logging.getLogger("deriv-volatility-engine")

app = FastAPI(title="SignalPro AI Sniper Engine")

# ==============================================================================
# CONFIGURATION & CREDENTIALS
# ==============================================================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
FEED_SECRET = os.getenv("FEED_SECRET", "").strip()

# Asset-Specific Sniper Thresholds (fixes R_25 silence while keeping R_75 selective)
SIGNAL_MIN_SCORE_BY_SYMBOL: Dict[str, int] = {
    "R_75": 75,
    "R_25": 60,
}
DEFAULT_SIGNAL_MIN_SCORE = 70

ADX_MIN_BY_SYMBOL: Dict[str, float] = {
    "R_75": 20.0,
    "R_25": 16.0,
}

RSI_LONG_MIN, RSI_LONG_MAX = 45.0, 75.0
RSI_SHORT_MIN, RSI_SHORT_MAX = 25.0, 55.0
MAX_EMA20_STRETCH_ATR = 1.75
MIN_BODY_RATIO = 0.30
MIN_ATR_PCT = 0.0002

# Tight Sniper Entry & Stop Loss Settings
TIGHT_SL_LOOKBACK = 3
TIGHT_SL_ATR_BUFFER = 0.30
MAX_SL_DISTANCE_ATR = 0.85
SNIPER_PULLBACK_WEIGHT = 0.50
SCAN_INTERVAL_SECONDS = 30

TIMEFRAMES: List[Tuple[str, int]] = [
    ("1h", 3600),
    ("30m", 1800),
    ("15m", 900),
    ("5m", 300),
    ("1m", 60),
]

ASSETS: List[Dict[str, str]] = [
    {"symbol": "R_75", "name": "Volatility 75 Index", "category": "Core High-Momentum"},
    {"symbol": "R_25", "name": "Volatility 25 Index", "category": "Core Steady-Trend"},
]

RELAY_CANDLE_CACHE: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
LAST_RELAY_PUSH_UTC: str = "Never"
LAST_SCAN_UTC: str = "Never"
LATEST_RESULTS: Dict[str, Dict[str, Any]] = {}
LAST_ALERTED_BAR: Dict[str, str] = {}


class DerivIngestPayload(BaseModel):
    candles_by_symbol: Dict[str, Dict[str, List[Dict[str, Any]]]]
    force_broadcast: bool = False


# ==============================================================================
# TECHNICAL INDICATORS & MULTI-TIMEFRAME AGGREGATION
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


def aggregate_candles(df: pd.DataFrame, factor: int, min_bars: int = 20) -> pd.DataFrame:
    if len(df) < min_bars or factor <= 1:
        return pd.DataFrame()
    trimmed = df.iloc[-(len(df) // factor) * factor :].reset_index(drop=True)
    if len(trimmed) < factor * 4:
        return pd.DataFrame()
    groups = trimmed.index // factor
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


def latest_tf_trend(df: pd.DataFrame, use_ema200: bool = False) -> str:
    if df.empty or len(df) < 20:
        return "N/A"
    ind = compute_indicators(df)
    idx = -2 if len(ind) >= 3 else -1
    return classify_trend(ind.iloc[idx], use_ema200=use_ema200)


# ==============================================================================
# DERIV DIRECT + RELAY CACHE LOADER (1H, 30M, 15M, 5M, 1M)
# ==============================================================================
async def fetch_deriv_direct(count: int = 240) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    result: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        a["symbol"]: {tf: [] for tf, _ in TIMEFRAMES} for a in ASSETS
    }
    ws_url = "wss://api.derivws.com/trading/v1/options/ws/public"
    req_id = 1
    try:
        async with websockets.connect(ws_url, open_timeout=10, close_timeout=5) as ws:
            for asset in ASSETS:
                sym = asset["symbol"]
                for tf_label, granularity in TIMEFRAMES:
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
                    await asyncio.sleep(0.05)
    except Exception as exc:
        logger.warning(f"Direct Deriv WS unavailable ({type(exc).__name__}); using relay cache.")
    return result


async def get_all_synthetic_candles() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    direct = await fetch_deriv_direct(count=240)
    combined: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for asset in ASSETS:
        sym = asset["symbol"]
        cached_sym = RELAY_CANDLE_CACHE.get(sym, {})
        combined[sym] = {}
        for tf_label, _ in TIMEFRAMES:
            d_tf = direct.get(sym, {}).get(tf_label, [])
            c_tf = cached_sym.get(tf_label, [])
            combined[sym][tf_label] = d_tf if len(d_tf) >= 20 else c_tf
    return combined


# ==============================================================================
# REVERSAL GUARD, SCORING & TIGHT SNIPER LEVELS
# ==============================================================================
def is_bullish_reversal_candle(df: pd.DataFrame) -> bool:
    if len(df) < 3:
        return False
    bar = df.iloc[-2]
    prev = df.iloc[-3]
    rng = max(float(bar["high"]) - float(bar["low"]), 1e-9)
    body = float(bar["close"]) - float(bar["open"])
    return body > 0 and (body / rng) >= 0.55 and float(bar["close"]) > float(prev["high"])


def is_bearish_reversal_candle(df: pd.DataFrame) -> bool:
    if len(df) < 3:
        return False
    bar = df.iloc[-2]
    prev = df.iloc[-3]
    rng = max(float(bar["high"]) - float(bar["low"]), 1e-9)
    body = float(bar["open"]) - float(bar["close"])
    return body > 0 and (body / rng) >= 0.55 and float(bar["close"]) < float(prev["low"])


def compute_mtf_conviction_score(
    trends: Dict[str, str],
    bias: str,
    adx: float,
    adx_min: float,
    adx_rising: bool,
    rsi: float,
    pullback_ok: bool,
    strong_candle: bool,
    min_score: int,
) -> Tuple[int, str, int]:
    if bias not in ("Bullish", "Bearish"):
        return 0, "NO BIAS", 0

    tf_order = ["1d", "4h", "1h", "30m", "15m", "5m", "1m"]
    aligned_count = sum(1 for tf in tf_order if trends.get(tf) == bias)

    score = int(round((aligned_count / len(tf_order)) * 40))
    if adx >= adx_min:
        score += 15
    if adx_rising:
        score += 10
    if (bias == "Bullish" and RSI_LONG_MIN <= rsi <= RSI_LONG_MAX) or (
        bias == "Bearish" and RSI_SHORT_MIN <= rsi <= RSI_SHORT_MAX
    ):
        score += 15
    if pullback_ok:
        score += 10
    if strong_candle:
        score += 10

    final_score = min(score, 100)
    label = (
        "SNIPER A+ (90-100)"
        if final_score >= 90
        else ("SNIPER SIGNAL" if final_score >= min_score else f"BELOW {min_score} (WAIT)")
    )
    return final_score, label, aligned_count


def compute_sniper_buy_levels(
    live_price: float, ema20: float, atr: float, micro_window: pd.DataFrame, decimals: int
) -> Tuple[float, float, float, float, float]:
    value_pocket = min(live_price, ema20 + (0.20 * atr))
    sniper_entry = (live_price * (1.0 - SNIPER_PULLBACK_WEIGHT)) + (value_pocket * SNIPER_PULLBACK_WEIGHT)
    sniper_entry = min(sniper_entry, live_price)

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
    live_price: float, ema20: float, atr: float, micro_window: pd.DataFrame, decimals: int
) -> Tuple[float, float, float, float, float]:
    value_pocket = max(live_price, ema20 - (0.20 * atr))
    sniper_entry = (live_price * (1.0 - SNIPER_PULLBACK_WEIGHT)) + (value_pocket * SNIPER_PULLBACK_WEIGHT)
    sniper_entry = max(sniper_entry, live_price)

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
    tf_candles: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    sym = asset["symbol"]
    name = asset["name"]
    min_score = SIGNAL_MIN_SCORE_BY_SYMBOL.get(sym, DEFAULT_SIGNAL_MIN_SCORE)
    adx_min = ADX_MIN_BY_SYMBOL.get(sym, 18.0)

    df_1h = candles_to_df(tf_candles.get("1h", []))
    df_30m = candles_to_df(tf_candles.get("30m", []))
    df_15m = candles_to_df(tf_candles.get("15m", []))
    df_5m = candles_to_df(tf_candles.get("5m", []))
    df_1m = candles_to_df(tf_candles.get("1m", []))

    if len(df_1h) < 40 or len(df_15m) < 40:
        return {
            "symbol": sym,
            "name": name,
            "category": asset["category"],
            "decision": "WAIT (DATA ERROR)",
            "signal": None,
            "price": "N/A",
            "tf_summary": "1D:N/A | 4H:N/A | 1H:N/A | 30m:N/A | 15m:N/A | 5m:N/A | 1m:N/A",
            "adx": 0.0,
            "rsi": 0.0,
            "score": 0,
            "grade": "NO DATA",
            "entry": None,
            "sl": None,
            "tp1": None,
            "tp2": None,
            "tp3": None,
            "freshness": "N/A",
            "rr": "1:0.0",
            "reason": "Awaiting Deriv candle feed (run deriv_relay.py).",
            "note": f"Awaiting clean data feed for {name}.",
            "bar_id": "",
        }

    df_4h = aggregate_candles(df_1h, factor=4, min_bars=30)
    df_1d = aggregate_candles(df_1h, factor=24, min_bars=48)

    trends: Dict[str, str] = {
        "1d": latest_tf_trend(df_1d, use_ema200=False),
        "4h": latest_tf_trend(df_4h, use_ema200=False),
        "1h": latest_tf_trend(df_1h, use_ema200=len(df_1h) >= 200),
        "30m": latest_tf_trend(df_30m, use_ema200=False),
        "15m": latest_tf_trend(df_15m, use_ema200=False),
        "5m": latest_tf_trend(df_5m, use_ema200=False),
        "1m": latest_tf_trend(df_1m, use_ema200=False),
    }

    df_15m_ind = compute_indicators(df_15m)
    bar_15m = df_15m_ind.iloc[-2]
    prev_15m = df_15m_ind.iloc[-3]

    # Use latest 1m/15m price so sniper entry matches current live market area
    if not df_1m.empty:
        live_price = float(df_1m.iloc[-1]["close"])
        latest_bar_id = str(df_1m.iloc[-1].get("epoch", len(df_1m)))
    else:
        live_price = float(df_15m_ind.iloc[-1]["close"])
        latest_bar_id = str(bar_15m.get("epoch", len(df_15m)))

    open_15m = float(bar_15m["open"])
    high_15m = float(bar_15m["high"])
    low_15m = float(bar_15m["low"])
    close_15m = float(bar_15m["close"])
    ema20_15m = float(bar_15m["ema20"])

    adx = float(bar_15m["adx"])
    prev_adx = float(prev_15m["adx"])
    adx_rising = adx >= prev_adx
    plus_di = float(bar_15m["plus_di"])
    minus_di = float(bar_15m["minus_di"])
    rsi = float(bar_15m["rsi"])
    atr = float(bar_15m["atr"])
    atr_pct = (atr / live_price) if live_price > 0 else 0.0

    # Allow 1H + 15m trend alignment (with 4H/1D adding extra score) so R_25 can trigger cleanly
    htf_mtf_bull = (trends["1h"] == "Bullish" and trends["15m"] == "Bullish") and (plus_di >= minus_di)
    htf_mtf_bear = (trends["1h"] == "Bearish" and trends["15m"] == "Bearish") and (minus_di >= plus_di)
    bias = "Bullish" if htf_mtf_bull else ("Bearish" if htf_mtf_bear else "Neutral")

    candle_range = max(high_15m - low_15m, 1e-9)
    body_ratio = abs(close_15m - open_15m) / candle_range

    recent_lows = df_15m_ind.iloc[-6:-1]["low"].min()
    recent_highs = df_15m_ind.iloc[-6:-1]["high"].max()
    stretch_atr = abs(live_price - ema20_15m) / max(atr, 1e-9)

    bull_pullback_ok = (recent_lows <= ema20_15m + (0.95 * atr)) and (stretch_atr <= MAX_EMA20_STRETCH_ATR)
    bear_pullback_ok = (recent_highs >= ema20_15m - (0.95 * atr)) and (stretch_atr <= MAX_EMA20_STRETCH_ATR)
    pullback_ok = bull_pullback_ok if bias == "Bullish" else (bear_pullback_ok if bias == "Bearish" else False)

    bull_candle_ok = (close_15m > open_15m) and (body_ratio >= MIN_BODY_RATIO)
    bear_candle_ok = (close_15m < open_15m) and (body_ratio >= MIN_BODY_RATIO)
    strong_candle = bull_candle_ok if bias == "Bullish" else (bear_candle_ok if bias == "Bearish" else False)

    score, grade, aligned_count = compute_mtf_conviction_score(
        trends, bias, adx, adx_min, adx_rising, rsi, pullback_ok, strong_candle, min_score
    )

    bull_reversal_blocked = bias == "Bearish" and (
        is_bullish_reversal_candle(df_15m) or is_bullish_reversal_candle(df_5m)
    )
    bear_reversal_blocked = bias == "Bullish" and (
        is_bearish_reversal_candle(df_15m) or is_bearish_reversal_candle(df_5m)
    )
    reversal_blocked = bull_reversal_blocked or bear_reversal_blocked

    decimals = 4 if live_price < 1000 else 2
    tf_summary = (
        f"1D:{trends['1d']} | 4H:{trends['4h']} | 1H:{trends['1h']} | "
        f"30m:{trends['30m']} | 15m:{trends['15m']} | 5m:{trends['5m']} | 1m:{trends['1m']}"
    )

    base = {
        "symbol": sym,
        "name": name,
        "category": asset["category"],
        "price": f"{live_price:,.4f}" if live_price < 1000 else f"{live_price:,.2f}",
        "tf_summary": tf_summary,
        "adx": round(adx, 1),
        "rsi": round(rsi, 2),
        "score": score,
        "grade": grade,
        "entry": None,
        "sl": None,
        "tp1": None,
        "tp2": None,
        "tp3": None,
        "freshness": "N/A",
        "rr": "1:2.5",
        "bar_id": latest_bar_id,
    }

    if atr_pct < MIN_ATR_PCT:
        return {
            **base,
            "decision": "WAIT (LOW VOLATILITY)",
            "signal": None,
            "rr": "1:0.0",
            "reason": f"ATR {atr_pct*100:.2f}% below min {MIN_ATR_PCT*100:.2f}%.",
            "note": f"Dead volatility on {name}. Standing aside.",
        }

    if reversal_blocked:
        return {
            **base,
            "decision": "WAIT (REVERSAL GUARD)",
            "signal": None,
            "rr": "1:0.0",
            "reason": f"Blocked {'SELL' if bull_reversal_blocked else 'BUY'} — strong opposite reversal candle on 15m/5m.",
            "note": f"Reversal guard blocked a counter-move signal on {name}.",
        }

    micro_window = df_15m_ind.iloc[-(TIGHT_SL_LOOKBACK + 1) : -1]

    if score >= min_score and bias in ("Bullish", "Bearish"):
        if bias == "Bullish":
            entry_px, sl_px, tp1_px, tp2_px, tp3_px = compute_sniper_buy_levels(
                live_price, ema20_15m, atr, micro_window, decimals
            )
            dist_atr = abs(live_price - entry_px) / max(atr, 1e-9)
            freshness = f"FRESH ({dist_atr:.2f}x ATR from live)" if dist_atr <= 0.6 else f"PULLBACK LIMIT ({dist_atr:.2f}x ATR)"
            return {
                **base,
                "decision": f"SNIPER BUY ({score}/100)",
                "signal": "BUY",
                "entry": entry_px,
                "sl": sl_px,
                "tp1": tp1_px,
                "tp2": tp2_px,
                "tp3": tp3_px,
                "freshness": freshness,
                "reason": f"Score {score}/100 (min {min_score}, {aligned_count}/7 TFs Bullish) | Tight SL | ADX {adx:.1f} | RSI {rsi:.1f}",
                "note": f"Sniper BUY ({score}/100) on {name} [{freshness}] — confirm live chart flow before entering.",
            }
        else:
            entry_px, sl_px, tp1_px, tp2_px, tp3_px = compute_sniper_sell_levels(
                live_price, ema20_15m, atr, micro_window, decimals
            )
            dist_atr = abs(live_price - entry_px) / max(atr, 1e-9)
            freshness = f"FRESH ({dist_atr:.2f}x ATR from live)" if dist_atr <= 0.6 else f"PULLBACK LIMIT ({dist_atr:.2f}x ATR)"
            return {
                **base,
                "decision": f"SNIPER SELL ({score}/100)",
                "signal": "SELL",
                "entry": entry_px,
                "sl": sl_px,
                "tp1": tp1_px,
                "tp2": tp2_px,
                "tp3": tp3_px,
                "freshness": freshness,
                "reason": f"Score {score}/100 (min {min_score}, {aligned_count}/7 TFs Bearish) | Tight SL | ADX {adx:.1f} | RSI {rsi:.1f}",
                "note": f"Sniper SELL ({score}/100) on {name} [{freshness}] — confirm live chart flow before entering.",
            }

    return {
        **base,
        "decision": f"WAIT ({score}/{min_score} MIN)",
        "signal": None,
        "rr": "1:0.0",
        "reason": f"Score {score}/100 vs {min_score} target ({aligned_count}/7 TFs aligned) | Bias: {bias} | ADX: {adx:.1f}",
        "note": f"Waiting for {min_score}/100 on {name} to issue a sniper signal.",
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
            f"🎯 SIGNALPRO SNIPER SIGNAL ({res['score']}/100) 🎯\n\n"
            f"{emoji} {res['decision']}\n"
            f"📌 Asset: {res['name']} ({res['symbol']})\n"
            f"🏆 Sniper Score: {res['score']}/100 ({res['grade']})\n"
            f"🧭 MTF Stack: {res['tf_summary']}\n"
            f"📊 ADX: {res['adx']} | RSI: {res['rsi']} | Live: {res['price']}\n"
            f"⚡ Entry Status: {res['freshness']}\n\n"
            f"🎯 Sniper Entry: {res['entry']}\n"
            f"🛑 Tight Stop Loss: {res['sl']}\n"
            f"✅ TP1 (1.5R — Move SL to BE): {res['tp1']}\n"
            f"✅ TP2 (2.5R): {res['tp2']}\n"
            f"✅ TP3 (3.5R): {res['tp3']}\n\n"
            f"👀 Trader Check: {res['note']}"
        )
    return (
        f"⏸️ SIGNALPRO SCANNER UPDATE ⏸️\n\n"
        f"📌 Asset: {res['name']} ({res['symbol']})\n"
        f"🏆 Sniper Score: {res['score']}/100 ({res['grade']})\n"
        f"🔹 Decision: {res['decision']}\n"
        f"🧭 MTF Stack: {res['tf_summary']}\n"
        f"💰 Live Price: {res['price']} | ADX: {res['adx']} | RSI: {res['rsi']}\n"
        f"🛑 Status Reason: {res['reason']}\n"
        f"💬 Quant Note: {res['note']}"
    )


async def run_market_scan(force_broadcast: bool = False) -> Dict[str, Dict[str, Any]]:
    global LAST_SCAN_UTC, LATEST_RESULTS
    all_candles = await get_all_synthetic_candles()
    updated: Dict[str, Dict[str, Any]] = {}

    for asset in ASSETS:
        sym = asset["symbol"]
        tf_data = all_candles.get(sym, {})
        res = evaluate_asset(asset, tf_data)
        updated[sym] = res

        # Deduplicate per 15m/signal direction so rapid 30s/1m ticks don't spam identical cards
        alert_key = f"{res['signal']}_{res['score']}_{res['entry']}"
        if res.get("signal") and LAST_ALERTED_BAR.get(sym) != alert_key:
            LAST_ALERTED_BAR[sym] = alert_key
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
        if any(tf_map.get(tf) for tf, _ in TIMEFRAMES):
            RELAY_CANDLE_CACHE[sym] = {
                tf: tf_map.get(tf, []) for tf, _ in TIMEFRAMES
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
                "tf_summary": "1D:N/A | 4H:N/A | 1H:N/A | 30m:N/A | 15m:N/A | 5m:N/A | 1m:N/A",
                "adx": 0.0,
                "rsi": 0.0,
                "score": 0,
                "grade": "LOADING",
                "freshness": "N/A",
                "rr": "1:0.0",
                "reason": "Initializing scanner...",
                "note": "Please refresh in a few seconds.",
            },
        )
        badge_bg = "#14532d" if res["signal"] == "BUY" else ("#7f1d1d" if res["signal"] == "SELL" else "#1e293b")
        badge_border = "#22c55e" if res["signal"] == "BUY" else ("#ef4444" if res["signal"] == "SELL" else "#475569")
        score_color = "#22c55e" if res["score"] >= 80 else ("#facc15" if res["score"] >= 60 else "#94a3b8")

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
            <div style="color:#38bdf8;font-size:12px;margin-bottom:8px;">
                {res['tf_summary']} | ADX: {res['adx']} | RSI: {res['rsi']}
            </div>
            <div style="color:#facc15;font-size:13px;margin-bottom:10px;">
                Status: {f"🎯 {res['freshness']} — Watch Chart Before Entry" if res.get("signal") else "⏸️ Waiting for Signal Threshold"} (R:R {res['rr']})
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
        <title>SignalPro AI Sniper Desk</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
    </head>
    <body style="background:#090d16;color:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:0;padding:24px;">
        <div style="max-width:740px;margin:0 auto;">
            <div style="text-align:center;margin-bottom:20px;">
                <h1 style="color:#38bdf8;margin:0 0 6px 0;font-size:24px;">🎯 SignalPro AI Sniper Desk</h1>
                <div style="color:#94a3b8;font-size:13px;">R_75 (75+) & R_25 (60+) • Live-Anchored Sniper Entry • Tight Micro-SL • Reversal Guard</div>
            </div>
            <a href="/trigger-broadcast" style="display:block;text-align:center;background:#2563eb;color:#ffffff;text-decoration:none;font-weight:700;padding:14px;border-radius:10px;margin-bottom:20px;">
                🚀 Force Check & Broadcast Status
            </a>
            {cards_html}
            <div style="text-align:center;color:#64748b;font-size:12px;margin-top:16px;">
                Last Scan: {LAST_SCAN_UTC} | Last Deriv Relay Push: {LAST_RELAY_PUSH_UTC}
            </div>
        </div>
    </body>
    </html>
    """