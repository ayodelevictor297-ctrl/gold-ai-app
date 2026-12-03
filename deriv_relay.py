
import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests
import websockets

# Load local .env variables when python-dotenv is installed.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ============================================================
# DERIV R_75 RELAY
# Real market data only.
# Sends candles to Render.
# DOES NOT place or manage trades.
# ============================================================

APP_NAME = "R_75 Deriv Relay"

DERIV_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"

# Your existing Render application.
RENDER_URL = os.getenv(
    "RENDER_URL",
    "https://gold-ai-app-vpd6.onrender.com"
).rstrip("/")

INGEST_URL = f"{RENDER_URL}/ingest-deriv"

# Must match FEED_SECRET configured in your Render environment.
FEED_SECRET = os.getenv("FEED_SECRET", "").strip()

# R_75 only.
SYMBOL = "R_75"

# Deriv candle intervals.
TIMEFRAMES = {
    "1h": 3600,
    "15m": 900,
    "5m": 300,
}

# Request enough history for the strategy.
CANDLE_COUNT = 240

# Minimum candle counts required before sending data.
MINIMUM_CANDLES = {
    "1h": 80,
    "15m": 60,
    "5m": 60,
}

# Poll every five minutes.
POLL_INTERVAL_SECONDS = 300

# Network timeouts.
WEBSOCKET_OPEN_TIMEOUT = 20
WEBSOCKET_RESPONSE_TIMEOUT = 25
RENDER_POST_TIMEOUT = 30

# Basic logging.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(APP_NAME)


# ============================================================
# CANDLE VALIDATION
# ============================================================

def validate_candles(
    candles: Any,
    timeframe: str,
) -> List[Dict[str, Any]]:
    """
    Validate and clean real Deriv candle data.

    No synthetic candles or fallback values are generated.
    """

    if not isinstance(candles, list):
        raise ValueError(f"{timeframe}: candle response is not a list")

    granularity = TIMEFRAMES[timeframe]
    cleaned: Dict[int, Dict[str, Any]] = {}

    for candle in candles:
        if not isinstance(candle, dict):
            continue

        try:
            epoch = int(candle["epoch"])
            open_price = float(candle["open"])
            high_price = float(candle["high"])
            low_price = float(candle["low"])
            close_price = float(candle["close"])

        except (KeyError, TypeError, ValueError):
            continue

        values = [
            open_price,
            high_price,
            low_price,
            close_price,
        ]

        # Reject invalid or non-positive prices.
        if not all(
            value > 0 and value < float("inf")
            for value in values
        ):
            continue

        # Reject impossible OHLC relationships.
        if high_price < low_price:
            continue

        if high_price < max(open_price, close_price):
            continue

        if low_price > min(open_price, close_price):
            continue

        # Reject invalid timestamps.
        if epoch <= 0:
            continue

        cleaned[epoch] = {
            "epoch": epoch,
            "open": open_price,
            "high": high_price,
            "low": low_price,
            "close": close_price,
        }

    result = [
        cleaned[epoch]
        for epoch in sorted(cleaned)
    ]

    minimum = MINIMUM_CANDLES[timeframe]

    if len(result) < minimum:
        raise ValueError(
            f"{timeframe}: only {len(result)} valid candles; "
            f"{minimum} required"
        )

    # Check that the latest returned candle is not excessively old.
    latest_epoch = result[-1]["epoch"]
    current_epoch = int(time.time())

    age_seconds = current_epoch - latest_epoch

    if age_seconds < 0:
        raise ValueError(
            f"{timeframe}: candle timestamp is in the future"
        )

    if age_seconds > granularity * 2.5:
        raise ValueError(
            f"{timeframe}: latest candle is stale "
            f"({age_seconds} seconds old)"
        )

    return result[-CANDLE_COUNT:]


# ============================================================
# DERIV WEBSOCKET REQUEST
# ============================================================

async def request_candles(
    websocket,
    symbol: str,
    timeframe: str,
    granularity: int,
    request_id: int,
) -> List[Dict[str, Any]]:
    """
    Request historical candles from Deriv.

    Uses the public market-data endpoint.
    No account authorization is required.
    """

    request = {
        "ticks_history": symbol,
        "adjust_start_time": 1,
        "count": CANDLE_COUNT,
        "end": "latest",
        "granularity": granularity,
        "style": "candles",
        "req_id": request_id,
    }

    await websocket.send(json.dumps(request))

    deadline = time.monotonic() + WEBSOCKET_RESPONSE_TIMEOUT

    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()

        if remaining <= 0:
            break

        raw_message = await asyncio.wait_for(
            websocket.recv(),
            timeout=remaining,
        )

        message = json.loads(raw_message)

        # Ignore messages belonging to another request.
        if message.get("req_id") != request_id:
            continue

        if message.get("error"):
            error_message = message["error"].get(
                "message",
                "Unknown Deriv API error",
            )

            raise RuntimeError(
                f"Deriv rejected {timeframe} request: {error_message}"
            )

        history = message.get("candles")

        if not isinstance(history, list):
            raise ValueError(
                f"Deriv returned no candle list for {timeframe}"
            )

        return history

    raise TimeoutError(
        f"Timed out waiting for Deriv {timeframe} candles"
    )


# ============================================================
# FETCH ALL TIMEFRAMES
# ============================================================

async def fetch_deriv_market_data() -> Dict[str, List[Dict[str, Any]]]:
    """
    Connect to Deriv and fetch:
      - 1H candles
      - 15M candles
      - 5M candles

    All three timeframes must pass validation.
    """

    collected: Dict[str, List[Dict[str, Any]]] = {}

    logger.info("Connecting to Deriv public market-data feed...")

    async with websockets.connect(
        DERIV_WS_URL,
        open_timeout=WEBSOCKET_OPEN_TIMEOUT,
        close_timeout=5,
        ping_interval=20,
        ping_timeout=20,
        max_size=5_000_000,
    ) as websocket:

        logger.info("Connected to Deriv.")

        request_id = 100

        for timeframe, granularity in TIMEFRAMES.items():
            logger.info(
                "Requesting %s candles for %s...",
                timeframe,
                SYMBOL,
            )

            raw_candles = await request_candles(
                websocket=websocket,
                symbol=SYMBOL,
                timeframe=timeframe,
                granularity=granularity,
                request_id=request_id,
            )

            request_id += 1

            valid_candles = validate_candles(
                raw_candles,
                timeframe,
            )

            collected[timeframe] = valid_candles

            logger.info(
                "%s: received %s valid candles.",
                timeframe,
                len(valid_candles),
            )

    return collected


# ============================================================
# SEND DATA TO RENDER
# ============================================================

def send_candles_to_render(
    candles_by_timeframe: Dict[str, List[Dict[str, Any]]],
) -> bool:
    """
    Send validated real candles to the Render application.

    The payload matches the main.py /ingest-deriv endpoint.
    """

    if not FEED_SECRET:
        raise RuntimeError(
            "FEED_SECRET is missing. Add the same non-empty "
            "FEED_SECRET to your local .env file and Render."
        )

    required_timeframes = {"1h", "15m", "5m"}

    if set(candles_by_timeframe.keys()) != required_timeframes:
        raise ValueError(
            "Refusing to send incomplete timeframe data."
        )

    payload = {
        "candles_by_symbol": {
            SYMBOL: candles_by_timeframe
        },
        "force_broadcast": False,
    }

    headers = {
        "Content-Type": "application/json",
        "x-feed-secret": FEED_SECRET,
    }

    logger.info("Sending R_75 candles to Render...")

    response = requests.post(
        INGEST_URL,
        json=payload,
        headers=headers,
        timeout=RENDER_POST_TIMEOUT,
    )

    if response.status_code < 200 or response.status_code >= 300:
        raise RuntimeError(
            f"Render rejected the candle feed. "
            f"HTTP {response.status_code}: "
            f"{response.text[:500]}"
        )

    logger.info(
        "Render accepted the candle feed. HTTP %s",
        response.status_code,
    )

    try:
        result = response.json()
        logger.info("Render response: %s", result)
    except ValueError:
        logger.info("Render returned a non-JSON success response.")

    return True


# ============================================================
# ONE COMPLETE RELAY CYCLE
# ============================================================

async def run_relay_cycle() -> None:
    """
    Fetch all required timeframes and send them to Render.

    If any timeframe fails validation, nothing is sent.
    """

    logger.info("Starting R_75 relay cycle.")

    candles = await fetch_deriv_market_data()

    send_candles_to_render(candles)

    logger.info("R_75 relay cycle completed successfully.")


# ============================================================
# MAIN LOOP
# ============================================================

async def main() -> None:
    logger.info("==========================================")
    logger.info("R_75 DERIV RELAY STARTED")
    logger.info("Symbol: %s", SYMBOL)
    logger.info("Timeframes: 1H, 15M, 5M")
    logger.info("Polling interval: %s seconds", POLL_INTERVAL_SECONDS)
    logger.info("Render endpoint: %s", INGEST_URL)
    logger.info("Signal-only system: no trades are placed.")
    logger.info("==========================================")

    if not FEED_SECRET:
        logger.error(
            "FEED_SECRET is missing. "
            "Set it before starting the relay."
        )
        return

    while True:
        cycle_started = time.monotonic()

        try:
            await run_relay_cycle()

        except asyncio.CancelledError:
            logger.info("Relay shutdown requested.")
            raise

        except Exception as error:
            logger.exception(
                "Relay cycle failed: %s",
                error,
            )

        elapsed = time.monotonic() - cycle_started

        sleep_seconds = max(
            1,
            POLL_INTERVAL_SECONDS - int(elapsed),
        )

        logger.info(
            "Next relay cycle in approximately %s seconds.",
            sleep_seconds,
        )

        await asyncio.sleep(sleep_seconds)


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        logger.info("R_75 relay stopped by user.")
