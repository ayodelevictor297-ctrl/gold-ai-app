
import asyncio
import html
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


# =============================================================================
# APPLICATION
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("signalpro-r75")

app = FastAPI(title="SignalPro R_75 Sniper Strategy")


# =============================================================================
# CONFIGURATION
# =============================================================================

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
FEED_SECRET = os.getenv("FEED_SECRET", "").strip()

ASSETS = [
    {
        "symbol": "R_75",
        "name": "Volatility 75 Index",
        "category": "Synthetic Indices",
    }
]

# Deriv candle timeframes
TIMEFRAMES = {
    "4h": 14400,
    "1h": 3600,
    "15m": 900,
    "5m": 300,
}

# Minimum candle history
MIN_CANDLES = {
    "1h": 100,
    "15m": 100,
    "5m": 100,
    "4h": 20,
}

CANDLE_COUNT = 300

# Strategy thresholds
SIGNAL_MIN_SCORE = 75
ADX_MIN = 18.0

RSI_LONG_MIN = 45.0
RSI_LONG_MAX = 70.0
RSI_SHORT_MIN = 30.0
RSI_SHORT_MAX = 55.0

MAX_EMA_STRETCH_ATR = 1.8
MIN_BODY_RATIO = 0.35

# Structure settings
STRUCTURE_LOOKBACK = 12
LIQUIDITY_LOOKBACK = 12
ZONE_LOOKBACK = 30

# Risk settings
SL_ATR_BUFFER = 0.25
MAX_SL_DISTANCE_ATR = 2.0
MIN_SL_DISTANCE_ATR = 0.20

# Operational settings
SCAN_INTERVAL_SECONDS = 60
RELAY_CACHE_MAX_AGE_SECONDS = 900


# =============================================================================
# GLOBAL STATE
# =============================================================================

RELAY_CANDLE_CACHE: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
RELAY_CACHE_RECEIVED_TS: Dict[str, float] = {}

LAST_RELAY_PUSH_UTC = "Never"
LAST_SCAN_UTC = "Never"

LATEST_RESULTS: Dict[str, Dict[str, Any]] = {}
LAST_ALERTED_BAR: Dict[str, str] = {}


# =============================================================================
# REQUEST MODEL
# =============================================================================

class DerivIngestPayload(BaseModel):
    candles_by_symbol: Dict[str, Dict[str, List[Dict[str, Any]]]]
    force_broadcast: bool = False


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def now_timestamp() -> float:
    return datetime.now(timezone.utc).timestamp()


def now_string() -> str:
    return datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


def empty_result(asset: Dict[str, str], reason: str) -> Dict[str, Any]:
    return {
        "symbol": asset["symbol"],
        "name": asset["name"],
        "category": asset["category"],
        "decision": "WAIT (NO VALID SETUP)",
        "signal": None,
        "price": "N/A",
        "trend_4h": "N/A",
        "trend_1h": "N/A",
        "trend_15m": "N/A",
        "trend_5m": "N/A",
        "structure": "Unavailable",
        "liquidity": "Unavailable",
        "fvg": "Unavailable",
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
        "reason": reason,
        "note": "Waiting for valid live market data. No trade has been executed.",
        "bar_id": "",
    }


# =============================================================================
# CANDLE VALIDATION
# =============================================================================

def candles_to_df(
    raw_candles: List[Dict[str, Any]],
    granularity: int,
) -> pd.DataFrame:

    if not raw_candles:
        return pd.DataFrame()

    df = pd.DataFrame(raw_candles)

    required = ["epoch", "open", "high", "low", "close"]

    if any(column not in df.columns for column in required):
        return pd.DataFrame()

    for column in required:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(subset=required).copy()

    if df.empty:
        return pd.DataFrame()

    df["epoch"] = df["epoch"].astype("int64")

    valid = (
        (df["high"] >= df["low"])
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
        & (df["open"] > 0)
        & (df["close"] > 0)
    )

    df = df.loc[valid].copy()

    df = (
        df.sort_values("epoch")
        .drop_duplicates("epoch", keep="last")
        .reset_index(drop=True)
    )

    # Exclude the currently forming candle.
    now = int(now_timestamp())

    df = df.loc[
        df["epoch"] + granularity <= now
    ].reset_index(drop=True)

    return df


def valid_live_feed(
    candles: List[Dict[str, Any]],
    granularity: int,
    minimum_count: int,
) -> bool:

    df = candles_to_df(candles, granularity)

    if len(df) < minimum_count:
        return False

    epochs = df["epoch"].to_numpy(dtype=np.int64)

    if len(epochs) < 2:
        return False

    if not np.all(np.diff(epochs) == granularity):
        return False

    latest_close = int(epochs[-1]) + granularity
    age = now_timestamp() - latest_close

    if age < 0 or age > granularity * 2:
        return False

    return True


# =============================================================================
# INDICATORS
# =============================================================================

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["ema20"] = df["close"].ewm(
        span=20,
        adjust=False,
    ).mean()

    df["ema50"] = df["close"].ewm(
        span=50,
        adjust=False,
    ).mean()

    df["ema200"] = df["close"].ewm(
        span=200,
        adjust=False,
    ).mean()

    # RSI
    delta = df["close"].diff()

    gain = delta.clip(lower=0).ewm(
        alpha=1 / 14,
        adjust=False,
    ).mean()

    loss = (-delta.clip(upper=0)).ewm(
        alpha=1 / 14,
        adjust=False,
    ).mean()

    rs = gain / loss.replace(0, np.nan)

    df["rsi"] = (
        100 - (100 / (1 + rs))
    ).fillna(50.0)

    # ATR
    previous_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    df["atr"] = tr.ewm(
        alpha=1 / 14,
        adjust=False,
    ).mean()

    # Directional movement and ADX
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = np.where(
        (up_move > down_move) & (up_move > 0),
        up_move,
        0.0,
    )

    minus_dm = np.where(
        (down_move > up_move) & (down_move > 0),
        down_move,
        0.0,
    )

    atr_smooth = tr.ewm(
        alpha=1 / 14,
        adjust=False,
    ).mean().replace(0, np.nan)

    df["plus_di"] = (
        100
        * pd.Series(plus_dm, index=df.index).ewm(
            alpha=1 / 14,
            adjust=False,
        ).mean()
        / atr_smooth
    ).fillna(0.0)

    df["minus_di"] = (
        100
        * pd.Series(minus_dm, index=df.index).ewm(
            alpha=1 / 14,
            adjust=False,
        ).mean()
        / atr_smooth
    ).fillna(0.0)

    denominator = (
        df["plus_di"] + df["minus_di"]
    ).replace(0, np.nan)

    dx = (
        100
        * (df["plus_di"] - df["minus_di"]).abs()
        / denominator
    ).fillna(0.0)

    df["adx"] = dx.ewm(
        alpha=1 / 14,
        adjust=False,
    ).mean().fillna(0.0)

    return df


def classify_trend(
    row: pd.Series,
    use_ema200: bool = False,
) -> str:

    close = float(row["close"])
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])

    if not all(
        np.isfinite(value)
        for value in [close, ema20, ema50, ema200]
    ):
        return "Neutral"

    bullish = (
        close > ema20
        and ema20 > ema50
        and (close > ema200 if use_ema200 else True)
    )

    bearish = (
        close < ema20
        and ema20 < ema50
        and (close < ema200 if use_ema200 else True)
    )

    if bullish:
        return "Bullish"

    if bearish:
        return "Bearish"

    return "Neutral"


# =============================================================================
# 4H CANDLES DERIVED FROM UTC-ALIGNED 1H DATA
# =============================================================================


def derive_4h_from_1h(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build UTC-aligned 4H candles from completed 1H candles.

    Only groups containing exactly four consecutive hourly
    candles are accepted. Incomplete groups are discarded.
    """

    if df.empty or len(df) < 80:
        return pd.DataFrame()

    required_columns = ["epoch", "open", "high", "low", "close"]

    if not all(column in df.columns for column in required_columns):
        return pd.DataFrame()

    work = df.copy()

    # Ensure timestamps and prices are numeric.
    for column in required_columns:
        work[column] = pd.to_numeric(
            work[column],
            errors="coerce",
        )

    work = work.dropna(subset=required_columns)

    if work.empty:
        return pd.DataFrame()

    work["epoch"] = work["epoch"].astype("int64")

    # Align every hourly candle to its UTC 4H bucket.
    work["bucket"] = (
        (work["epoch"] // 14400) * 14400
    ).astype("int64")

    work = work.sort_values("epoch")

    output = []

    for _, group in work.groupby("bucket", sort=True):
        group = group.sort_values("epoch")

        if len(group) != 4:
            continue

        # Calculate the bucket timestamp from the first candle.
        bucket_start = int(
            (int(group["epoch"].iloc[0]) // 14400) * 14400
        )

        expected = [
            bucket_start,
            bucket_start + 3600,
            bucket_start + 7200,
            bucket_start + 10800,
        ]

        actual = group["epoch"].tolist()

        if actual != expected:
            continue

        output.append(
            {
                "epoch": bucket_start,
                "open": float(group.iloc[0]["open"]),
                "high": float(group["high"].max()),
                "low": float(group["low"].min()),
                "close": float(group.iloc[-1]["close"]),
            }
        )

    result = pd.DataFrame(output)

    if result.empty:
        return pd.DataFrame()

    return (
        result.sort_values("epoch")
        .reset_index(drop=True)
    )

# =============================================================================
# MARKET STRUCTURE: BOS AND CHoCH
# =============================================================================

def detect_structure(
    df: pd.DataFrame,
    lookback: int = STRUCTURE_LOOKBACK,
) -> Dict[str, Any]:

    if len(df) < lookback + 3:
        return {
            "direction": "Neutral",
            "event": "No structure",
            "bullish_break": False,
            "bearish_break": False,
        }

    current = df.iloc[-1]
    previous = df.iloc[-(lookback + 1):-1]

    previous_high = float(previous["high"].max())
    previous_low = float(previous["low"].min())

    close = float(current["close"])

    bullish_break = close > previous_high
    bearish_break = close < previous_low

    if bullish_break:
        return {
            "direction": "Bullish",
            "event": "Bullish BOS",
            "bullish_break": True,
            "bearish_break": False,
        }

    if bearish_break:
        return {
            "direction": "Bearish",
            "event": "Bearish BOS",
            "bullish_break": False,
            "bearish_break": True,
        }

    return {
        "direction": "Neutral",
        "event": "No confirmed break",
        "bullish_break": False,
        "bearish_break": False,
    }


# =============================================================================
# LIQUIDITY SWEEP DETECTION
# =============================================================================

def detect_liquidity_sweep(
    df: pd.DataFrame,
) -> Dict[str, Any]:

    if len(df) < LIQUIDITY_LOOKBACK + 3:
        return {
            "direction": None,
            "description": "Insufficient history",
            "level": None,
        }

    current = df.iloc[-1]

    previous = df.iloc[
        -(LIQUIDITY_LOOKBACK + 1):-1
    ]

    prior_low = float(previous["low"].min())
    prior_high = float(previous["high"].max())

    low = float(current["low"])
    high = float(current["high"])
    close = float(current["close"])

    # Price trades below an earlier low and closes back above it.
    bullish_sweep = (
        low < prior_low
        and close > prior_low
    )

    # Price trades above an earlier high and closes back below it.
    bearish_sweep = (
        high > prior_high
        and close < prior_high
    )

    if bullish_sweep:
        return {
            "direction": "Bullish",
            "description": "Possible sell-side liquidity sweep",
            "level": prior_low,
        }

    if bearish_sweep:
        return {
            "direction": "Bearish",
            "description": "Possible buy-side liquidity sweep",
            "level": prior_high,
        }

    return {
        "direction": None,
        "description": "No confirmed sweep",
        "level": None,
    }


# =============================================================================
# FAIR VALUE GAP DETECTION
# =============================================================================

def detect_fvg(
    df: pd.DataFrame,
) -> Dict[str, Any]:

    if len(df) < 3:
        return {
            "direction": None,
            "low": None,
            "high": None,
            "description": "Insufficient history",
        }

    first = df.iloc[-3]
    latest = df.iloc[-1]

    # Three-candle bullish imbalance.
    if float(latest["low"]) > float(first["high"]):
        return {
            "direction": "Bullish",
            "low": float(first["high"]),
            "high": float(latest["low"]),
            "description": "Bullish FVG",
        }

    # Three-candle bearish imbalance.
    if float(latest["high"]) < float(first["low"]):
        return {
            "direction": "Bearish",
            "low": float(latest["high"]),
            "high": float(first["low"]),
            "description": "Bearish FVG",
        }

    return {
        "direction": None,
        "low": None,
        "high": None,
        "description": "No fresh FVG",
    }


# =============================================================================
# SUPPLY AND DEMAND PROXIMITY
# =============================================================================

def detect_zone(
    df: pd.DataFrame,
    direction: str,
    atr: float,
) -> Dict[str, Any]:

    if len(df) < ZONE_LOOKBACK + 2 or atr <= 0:
        return {
            "near": False,
            "description": "No valid zone",
        }

    history = df.iloc[-(ZONE_LOOKBACK + 1):-1]
    price = float(df.iloc[-1]["close"])

    if direction == "Bullish":
        zone_low = float(history["low"].min())
        zone_high = zone_low + (0.50 * atr)

        near = (
            zone_low - 0.25 * atr
            <= price
            <= zone_high + 0.75 * atr
        )

        return {
            "near": near,
            "description": "Demand-area proximity" if near else "Away from demand area",
            "low": zone_low,
            "high": zone_high,
        }

    zone_high = float(history["high"].max())
    zone_low = zone_high - (0.50 * atr)

    near = (
        zone_low - 0.75 * atr
        <= price
        <= zone_high + 0.25 * atr
    )

    return {
        "near": near,
        "description": "Supply-area proximity" if near else "Away from supply area",
        "low": zone_low,
        "high": zone_high,
    }


# =============================================================================
# 5M ENTRY CONFIRMATION
# =============================================================================

def detect_5m_confirmation(
    df: pd.DataFrame,
    direction: str,
) -> bool:

    if len(df) < 5:
        return False

    current = df.iloc[-1]
    previous = df.iloc[-2]

    open_price = float(current["open"])
    close_price = float(current["close"])
    high = float(current["high"])
    low = float(current["low"])

    candle_range = max(high - low, 1e-9)
    body_ratio = abs(close_price - open_price) / candle_range

    if direction == "Bullish":

        bullish_body = (
            close_price > open_price
            and body_ratio >= 0.35
        )

        bullish_reclaim = (
            close_price > float(previous["high"])
        )

        return bullish_body and bullish_reclaim

    bearish_body = (
        close_price < open_price
        and body_ratio >= 0.35
    )

    bearish_reclaim = (
        close_price < float(previous["low"])
    )

    return bearish_body and bearish_reclaim


# =============================================================================
# CONFLUENCE SCORE
# =============================================================================

def calculate_score(
    direction: str,
    trend_4h: str,
    trend_1h: str,
    trend_15m: str,
    structure: Dict[str, Any],
    sweep: Dict[str, Any],
    fvg: Dict[str, Any],
    zone: Dict[str, Any],
    confirmation_5m: bool,
    adx: float,
    rsi: float,
) -> Tuple[int, List[str]]:

    score = 0
    reasons = []

    # Higher timeframe agreement: 25 points
    if trend_4h == direction and trend_1h == direction:
        score += 25
        reasons.append("4H and 1H trend aligned")

    elif trend_1h == direction:
        score += 15
        reasons.append("1H trend aligned")

    # 15M trend: 10 points
    if trend_15m == direction:
        score += 10
        reasons.append("15M trend aligned")

    # Structure: 15 points
    if structure["direction"] == direction:
        score += 15
        reasons.append(structure["event"])

    # Liquidity sweep: 15 points
    if sweep["direction"] == direction:
        score += 15
        reasons.append(sweep["description"])

    # FVG: 10 points
    if fvg["direction"] == direction:
        score += 10
        reasons.append(fvg["description"])

    # Supply/demand: 5 points
    if zone.get("near"):
        score += 5
        reasons.append(zone["description"])

    # 5M confirmation: 10 points
    if confirmation_5m:
        score += 10
        reasons.append("5M entry confirmation")

    # Momentum: 5 points
    if adx >= ADX_MIN:
        score += 3
        reasons.append("ADX momentum")

    if direction == "Bullish" and RSI_LONG_MIN <= rsi <= RSI_LONG_MAX:
        score += 2
        reasons.append("RSI bullish range")

    elif direction == "Bearish" and RSI_SHORT_MIN <= rsi <= RSI_SHORT_MAX:
        score += 2
        reasons.append("RSI bearish range")

    return min(score, 100), reasons


# =============================================================================
# STRUCTURAL ENTRY, STOP-LOSS AND TARGETS
# =============================================================================

def calculate_levels(
    df_5m: pd.DataFrame,
    direction: str,
    atr: float,
    decimals: int,
) -> Optional[Tuple[float, float, float, float, float]]:

    if len(df_5m) < 6 or atr <= 0:
        return None

    current = df_5m.iloc[-1]
    recent = df_5m.iloc[-6:-1]

    price = float(current["close"])

    # Planned entry reference, not a confirmed execution.
    entry = price

    if direction == "Bullish":

        structural_low = float(recent["low"].min())

        stop = structural_low - (SL_ATR_BUFFER * atr)

        risk = entry - stop

        if risk <= 0:
            return None

    else:

        structural_high = float(recent["high"].max())

        stop = structural_high + (SL_ATR_BUFFER * atr)

        risk = stop - entry

        if risk <= 0:
            return None

    risk_atr = risk / atr

    if not MIN_SL_DISTANCE_ATR <= risk_atr <= MAX_SL_DISTANCE_ATR:
        return None

    if direction == "Bullish":
        targets = [
            entry + 1.5 * risk,
            entry + 2.5 * risk,
            entry + 3.5 * risk,
        ]
    else:
        targets = [
            entry - 1.5 * risk,
            entry - 2.5 * risk,
            entry - 3.5 * risk,
        ]

    return (
        round(entry, decimals),
        round(stop, decimals),
        round(targets[0], decimals),
        round(targets[1], decimals),
        round(targets[2], decimals),
    )


# =============================================================================
# MAIN STRATEGY ENGINE
# =============================================================================

def evaluate_asset(
    asset: Dict[str, str],
    candles: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:

    symbol = asset["symbol"]

    # Validate each required timeframe.
    for timeframe in ("1h", "15m", "5m"):

        if not valid_live_feed(
            candles.get(timeframe, []),
            TIMEFRAMES[timeframe],
            MIN_CANDLES[timeframe],
        ):
            return empty_result(
                asset,
                f"Missing, stale or irregular {timeframe} candle feed.",
            )

    df_1h = candles_to_df(candles["1h"], 3600)
    df_15m = candles_to_df(candles["15m"], 900)
    df_5m = candles_to_df(candles["5m"], 300)

    df_4h = derive_4h_from_1h(df_1h)

    if len(df_4h) < MIN_CANDLES["4h"]:
        return empty_result(
            asset,
            "Not enough complete 4H candles.",
        )

    df_4h = compute_indicators(df_4h)
    df_1h = compute_indicators(df_1h)
    df_15m = compute_indicators(df_15m)
    df_5m = compute_indicators(df_5m)

    bar_4h = df_4h.iloc[-1]
    bar_1h = df_1h.iloc[-1]
    bar_15m = df_15m.iloc[-1]
    bar_5m = df_5m.iloc[-1]

    trend_4h = classify_trend(bar_4h)
    trend_1h = classify_trend(
        bar_1h,
        use_ema200=len(df_1h) >= 200,
    )
    trend_15m = classify_trend(bar_15m)
    trend_5m = classify_trend(bar_5m)

    price = float(bar_5m["close"])
    atr = float(bar_15m["atr"])
    adx = float(bar_15m["adx"])
    rsi = float(bar_15m["rsi"])

    if not all(
        np.isfinite(value)
        for value in [price, atr, adx, rsi]
    ) or price <= 0 or atr <= 0:
        return empty_result(asset, "Invalid indicator values.")

    if trend_4h not in ("Bullish", "Bearish"):
        return empty_result(
            asset,
            "4H market direction is neutral. Waiting.",
        )

    # We only trade in the direction of the 4H bias.
    direction = trend_4h

    # Structure and price-action analysis.
    structure = detect_structure(df_15m)
    sweep = detect_liquidity_sweep(df_15m)
    fvg = detect_fvg(df_15m)

    zone = detect_zone(
        df_1h,
        direction,
        atr,
    )

    confirmation_5m = detect_5m_confirmation(
        df_5m,
        direction,
    )

    score, score_reasons = calculate_score(
        direction=direction,
        trend_4h=trend_4h,
        trend_1h=trend_1h,
        trend_15m=trend_15m,
        structure=structure,
        sweep=sweep,
        fvg=fvg,
        zone=zone,
        confirmation_5m=confirmation_5m,
        adx=adx,
        rsi=rsi,
    )

    decimals = 4 if price < 1000 else 2

    base = {
        "symbol": symbol,
        "name": asset["name"],
        "category": asset["category"],
        "price": f"{price:,.{decimals}f}",
        "trend_4h": trend_4h,
        "trend_1h": trend_1h,
        "trend_15m": trend_15m,
        "trend_5m": trend_5m,
        "structure": structure["event"],
        "liquidity": sweep["description"],
        "fvg": fvg["description"],
        "adx": round(adx, 2),
        "rsi": round(rsi, 2),
        "score": score,
        "grade": (
            "A+ CONFLUENCE" if score >= 90
            else "SOLID CONFLUENCE" if score >= SIGNAL_MIN_SCORE
            else "WAIT"
        ),
        "entry": None,
        "sl": None,
        "tp1": None,
        "tp2": None,
        "tp3": None,
        "rr": "1:0.0",
        "bar_id": str(int(bar_5m["epoch"])),
    }

    # Avoid excessively stretched entries.
    stretch = abs(
        price - float(bar_5m["ema20"])
    ) / max(float(bar_5m["atr"]), 1e-9)

    if stretch > MAX_EMA_STRETCH_ATR:
        return {
            **base,
            "decision": "WAIT (PRICE EXTENDED)",
            "signal": None,
            "reason": "Price is too far from its 5M EMA20 reference.",
            "note": "Waiting for a better pullback rather than chasing price.",
        }

    # Require trend alignment on the higher timeframes.
    if trend_1h != direction or trend_15m != direction:
        return {
            **base,
            "decision": "WAIT (TIMEFRAME CONFLICT)",
            "signal": None,
            "reason": "4H, 1H and 15M direction are not fully aligned.",
            "note": "The strategy will not force a trade against the higher-timeframe bias.",
        }

    # Require the liquidity sweep and structure break to agree.
    if sweep["direction"] != direction:
        return {
            **base,
            "decision": "WAIT (NO LIQUIDITY SWEEP)",
            "signal": None,
            "reason": "No matching 15M liquidity sweep has been confirmed.",
            "note": "Waiting for a price-action setup in the 4H direction.",
        }

    if structure["direction"] != direction:
        return {
            **base,
            "decision": "WAIT (NO STRUCTURE BREAK)",
            "signal": None,
            "reason": "No matching 15M break of structure has been confirmed.",
            "note": "A sweep alone is not enough to produce a signal.",
        }

    if not confirmation_5m:
        return {
            **base,
            "decision": "WAIT (5M CONFIRMATION)",
            "signal": None,
            "reason": "The 5M entry confirmation is not present yet.",
            "note": "Waiting for a completed 5M confirmation candle.",
        }

    if score < SIGNAL_MIN_SCORE:
        return {
            **base,
            "decision": f"WAIT ({score}/{SIGNAL_MIN_SCORE})",
            "signal": None,
            "reason": "Insufficient strategy confluence: " + ", ".join(score_reasons),
            "note": "The setup has not reached the minimum score.",
        }

    levels = calculate_levels(
        df_5m,
        direction,
        atr,
        decimals,
    )

    if levels is None:
        return {
            **base,
            "decision": "WAIT (RISK FILTER)",
            "signal": None,
            "reason": "Structural stop-loss is invalid or outside the permitted ATR range.",
            "note": "No artificial stop-loss adjustment will be used.",
        }

    entry, stop, tp1, tp2, tp3 = levels

    signal = "BUY" if direction == "Bullish" else "SELL"

    return {
        **base,
        "decision": f"SNIPER {signal} ({score}/100)",
        "signal": signal,
        "entry": entry,
        "sl": stop,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "rr": "1:2.5",
        "reason": " | ".join(score_reasons),
        "note": (
            "Planned entry reference only. Wait for price to reach "
            "the level and manually confirm before considering a trade. "
            "No order has been placed."
        ),
    }


# =============================================================================
# DERIV DATA FETCHING
# ==============================================================================

async def fetch_deriv_direct() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:

    result = {
        asset["symbol"]: {
            "1h": [],
            "15m": [],
            "5m": [],
        }
        for asset in ASSETS
    }

    ws_url = "wss://api.derivws.com/trading/v1/options/ws/public"

    try:
        async with websockets.connect(
            ws_url,
            open_timeout=10,
            close_timeout=5,
        ) as ws:

            req_id = 1

            for asset in ASSETS:
                symbol = asset["symbol"]

                for timeframe in ("1h", "15m", "5m"):

                    request = {
                        "ticks_history": symbol,
                        "adjust_start_time": 1,
                        "count": CANDLE_COUNT,
                        "end": "latest",
                        "granularity": TIMEFRAMES[timeframe],
                        "style": "candles",
                        "req_id": req_id,
                    }

                    await ws.send(json.dumps(request))

                    response = json.loads(
                        await asyncio.wait_for(
                            ws.recv(),
                            timeout=15,
                        )
                    )

                    if response.get("error"):
                        logger.warning(
                            "Deriv error for %s %s: %s",
                            symbol,
                            timeframe,
                            response["error"].get("message", "Unknown"),
                        )
                    else:
                        result[symbol][timeframe] = response.get(
                            "candles",
                            [],
                        )

                    req_id += 1
                    await asyncio.sleep(0.10)

    except Exception as exc:
        logger.warning(
            "Direct Deriv connection unavailable: %s",
            type(exc).__name__,
        )

    return result


async def get_all_synthetic_candles():

    direct = await fetch_deriv_direct()
    combined = {}

    for asset in ASSETS:
        symbol = asset["symbol"]

        direct_data = direct.get(symbol, {})

        direct_valid = all(
            valid_live_feed(
                direct_data.get(tf, []),
                TIMEFRAMES[tf],
                MIN_CANDLES[tf],
            )
            for tf in ("1h", "15m", "5m")
        )

        if direct_valid:
            combined[symbol] = direct_data
            continue

        cache = RELAY_CANDLE_CACHE.get(symbol, {})

        cache_age = (
            now_timestamp()
            - RELAY_CACHE_RECEIVED_TS.get(symbol, 0.0)
        )

        cache_valid = (
            0 <= cache_age <= RELAY_CACHE_MAX_AGE_SECONDS
            and all(
                valid_live_feed(
                    cache.get(tf, []),
                    TIMEFRAMES[tf],
                    MIN_CANDLES[tf],
                )
                for tf in ("1h", "15m", "5m")
            )
        )

        combined[symbol] = cache if cache_valid else {
            "1h": [],
            "15m": [],
            "5m": [],
        }

    return combined


# =============================================================================
# TELEGRAM
# =============================================================================

def send_telegram_message(message: str) -> None:

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return

    try:
        response = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": message,
            },
            timeout=10,
        )

        if not response.ok:
            logger.warning(
                "Telegram returned HTTP %s",
                response.status_code,
            )

    except Exception as exc:
        logger.warning(
            "Telegram send error: %s",
            type(exc).__name__,
        )


def format_telegram_card(res: Dict[str, Any]) -> str:

    if res.get("signal"):

        emoji = "🟢" if res["signal"] == "BUY" else "🔴"

        return (
            f"🎯 SIGNALPRO R_75 SNIPER ALERT\n\n"
            f"{emoji} {res['decision']}\n"
            f"Asset: {res['name']} ({res['symbol']})\n"
            f"Confluence: {res['score']}/100\n\n"
            f"4H: {res['trend_4h']}\n"
            f"1H: {res['trend_1h']}\n"
            f"15M: {res['trend_15m']}\n"
            f"5M: {res['trend_5m']}\n\n"
            f"Structure: {res['structure']}\n"
            f"Liquidity: {res['liquidity']}\n"
            f"FVG: {res['fvg']}\n\n"
            f"Price: {res['price']}\n"
            f"Entry reference: {res['entry']}\n"
            f"Stop loss: {res['sl']}\n"
            f"TP1: {res['tp1']}\n"
            f"TP2: {res['tp2']}\n"
            f"TP3: {res['tp3']}\n\n"
            f"ADX: {res['adx']} | RSI: {res['rsi']}\n"
            f"Reasons: {res['reason']}\n\n"
            f"MANUAL CONFIRMATION REQUIRED.\n"
            f"No trade has been executed."
        )

    return (
        f"⏸ SIGNALPRO R_75 STATUS\n\n"
        f"Decision: {res['decision']}\n"
        f"Score: {res['score']}/100\n"
        f"Price: {res['price']}\n"
        f"4H: {res['trend_4h']}\n"
        f"1H: {res['trend_1h']}\n"
        f"15M: {res['trend_15m']}\n"
        f"5M: {res['trend_5m']}\n"
        f"Structure: {res['structure']}\n"
        f"Liquidity: {res['liquidity']}\n"
        f"FVG: {res['fvg']}\n"
        f"Reason: {res['reason']}\n"
    )


# =============================================================================
# MARKET SCANNER
# =============================================================================

async def run_market_scan(
    force_broadcast: bool = False,
) -> Dict[str, Dict[str, Any]]:

    global LAST_SCAN_UTC, LATEST_RESULTS

    all_candles = await get_all_synthetic_candles()

    updated = {}

    for asset in ASSETS:

        symbol = asset["symbol"]

        data = all_candles.get(symbol, {})

        result = evaluate_asset(asset, data)

        updated[symbol] = result

        signal = result.get("signal")

        alert_key = (
            f"{signal}_{result['bar_id']}"
            if signal
            else ""
        )

        if signal and LAST_ALERTED_BAR.get(symbol) != alert_key:
            LAST_ALERTED_BAR[symbol] = alert_key

            send_telegram_message(
                format_telegram_card(result)
            )

        elif force_broadcast:
            send_telegram_message(
                format_telegram_card(result)
            )

    LATEST_RESULTS = updated
    LAST_SCAN_UTC = now_string()

    return updated


async def background_scanner_loop():

    await asyncio.sleep(3)

    while True:

        try:
            await run_market_scan()

        except Exception:
            logger.exception("Market scanner error")

        await asyncio.sleep(SCAN_INTERVAL_SECONDS)


@app.on_event("startup")
async def on_startup():

    asyncio.create_task(
        background_scanner_loop()
    )


# =============================================================================
# RELAY INGEST ENDPOINT
# =============================================================================

@app.post("/ingest-deriv")
async def ingest_deriv(
    payload: DerivIngestPayload,
    x_feed_secret: Optional[str] = Header(default=None),
):

    global LAST_RELAY_PUSH_UTC

    if FEED_SECRET and x_feed_secret != FEED_SECRET:
        raise HTTPException(
            status_code=401,
            detail="Invalid feed secret",
        )

    cached = []

    for symbol, tf_map in payload.candles_by_symbol.items():

        if symbol != "R_75":
            continue

        if not all(
            valid_live_feed(
                tf_map.get(tf, []),
                TIMEFRAMES[tf],
                MIN_CANDLES[tf],
            )
            for tf in ("1h", "15m", "5m")
        ):
            logger.warning(
                "Rejected incomplete or invalid relay feed for %s",
                symbol,
            )
            continue

        RELAY_CANDLE_CACHE[symbol] = {
            "1h": tf_map["1h"],
            "15m": tf_map["15m"],
            "5m": tf_map["5m"],
        }

        RELAY_CACHE_RECEIVED_TS[symbol] = now_timestamp()

        cached.append(symbol)

    if cached:
        LAST_RELAY_PUSH_UTC = now_string()

    await run_market_scan(
        force_broadcast=payload.force_broadcast
    )

    return {
        "status": "accepted",
        "symbols_cached": cached,
        "pushed_at": LAST_RELAY_PUSH_UTC,
    }


# =============================================================================
# MANUAL BROADCAST ENDPOINT
# =============================================================================

@app.get("/trigger-broadcast")
async def trigger_broadcast():

    results = await run_market_scan(
        force_broadcast=True
    )

    return {
        "status": "broadcast_sent",
        "scanned_at": LAST_SCAN_UTC,
        "assets": list(results.keys()),
    }


# =============================================================================
# DASHBOARD
# =============================================================================

@app.get("/", response_class=HTMLResponse)
async def dashboard():

    cards = ""

    for asset in ASSETS:

        symbol = asset["symbol"]

        res = LATEST_RESULTS.get(
            symbol,
            empty_result(
                asset,
                "Scanner is initializing. Waiting for Deriv data.",
            ),
        )

        signal = res.get("signal")

        badge = (
            "#14532d" if signal == "BUY"
            else "#7f1d1d" if signal == "SELL"
            else "#1e293b"
        )

        score_color = (
            "#22c55e" if res["score"] >= 85
            else "#facc15" if res["score"] >= SIGNAL_MIN_SCORE
            else "#94a3b8"
        )

        levels = ""

        if signal:

            levels = f"""
            <div class="levels">
                <div>Entry reference: <b>{html.escape(str(res['entry']))}</b></div>
                <div>Stop loss: <b>{html.escape(str(res['sl']))}</b></div>
                <div>TP1: <b>{html.escape(str(res['tp1']))}</b></div>
                <div>TP2: <b>{html.escape(str(res['tp2']))}</b></div>
                <div>TP3: <b>{html.escape(str(res['tp3']))}</b></div>
            </div>
            """

        cards += f"""
        <section class="card">
            <div class="top">
                <div>
                    <h2>{html.escape(res['name'])}</h2>
                    <small>{html.escape(symbol)} · {html.escape(res['category'])}</small>
                </div>
                <span class="badge" style="background:{badge}">
                    {html.escape(res['decision'])}
                </span>
            </div>

            <div class="price">{html.escape(str(res['price']))}</div>

            <div class="score" style="color:{score_color}">
                Confluence score: {res['score']}/100 · {html.escape(res['grade'])}
            </div>

            <div class="trends">
                4H: {html.escape(res['trend_4h'])} |
                1H: {html.escape(res['trend_1h'])} |
                15M: {html.escape(res['trend_15m'])} |
                5M: {html.escape(res['trend_5m'])}
            </div>

            <div class="detail">
                <p>Structure: {html.escape(res['structure'])}</p>
                <p>Liquidity: {html.escape(res['liquidity'])}</p>
                <p>FVG: {html.escape(res['fvg'])}</p>
                <p>ADX: {res['adx']} | RSI: {res['rsi']}</p>
            </div>

            {levels}

            <div class="reason">
                <b>Analysis:</b><br>
                {html.escape(res['reason'])}
            </div>

            <p class="note">{html.escape(res['note'])}</p>
        </section>
        """

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>SignalPro R_75 Sniper Desk</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">

        <style>
            body {{
                background:#090d16;
                color:#f1f5f9;
                font-family:Arial,sans-serif;
                margin:0;
                padding:22px;
            }}
            .container {{
                max-width:780px;
                margin:auto;
            }}
            h1 {{
                color:#38bdf8;
                text-align:center;
            }}
            .subtitle {{
                text-align:center;
                color:#94a3b8;
                margin-bottom:22px;
            }}
            .card {{
                background:#111827;
                border:1px solid #1f2937;
                border-radius:12px;
                padding:18px;
                margin-bottom:16px;
            }}
            .top {{
                display:flex;
                justify-content:space-between;
                align-items:center;
                gap:10px;
            }}
            h2 {{
                margin:0 0 5px 0;
                font-size:20px;
            }}
            small,.note {{
                color:#94a3b8;
            }}
            .badge {{
                padding:8px;
                border-radius:6px;
                font-size:12px;
            }}
            .price {{
                font-size:32px;
                font-weight:bold;
                margin-top:18px;
            }}
            .score {{
                margin:8px 0;
                font-weight:bold;
            }}
            .trends {{
                color:#38bdf8;
                margin:14px 0;
                line-height:1.7;
            }}
            .detail,.reason {{
                background:#0b1120;
                padding:12px;
                border-radius:8px;
                margin-top:10px;
                font-size:13px;
                line-height:1.6;
            }}
            .levels {{
                display:grid;
                grid-template-columns:repeat(2,1fr);
                gap:10px;
                background:#0f172a;
                padding:12px;
                border-radius:8px;
                margin-top:12px;
                font-size:13px;
            }}
            .note {{
                font-size:12px;
                line-height:1.5;
            }}
            .button {{
                display:block;
                text-align:center;
                background:#2563eb;
                color:white;
                text-decoration:none;
                padding:14px;
                border-radius:8px;
                margin-bottom:20px;
                font-weight:bold;
            }}
            @media(max-width:500px) {{
                .top {{align-items:flex-start;flex-direction:column}}
                .levels {{grid-template-columns:1fr}}
            }}
        </style>
    </head>

    <body>
        <main class="container">
            <h1>SignalPro R_75 Sniper Desk</h1>

            <div class="subtitle">
                4H Bias · 1H Structure · 15M Setup · 5M Confirmation
            </div>

            <a class="button" href="/trigger-broadcast">
                Check Market and Broadcast Status
            </a>

            {cards}

            <div class="subtitle">
                Last scan: {html.escape(LAST_SCAN_UTC)}<br>
                Last valid relay update: {html.escape(LAST_RELAY_PUSH_UTC)}
            </div>
        </main>
    </body>
    </html>
    """
