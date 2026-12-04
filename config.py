"""Runtime configuration for the read-only Deriv sniper.

Market data uses the public Deriv WebSocket and an app id only.
This process never authorizes an account and never places orders.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


SYMBOLS: tuple[str, ...] = ("R_75", "R_25")

# Label -> candle width in seconds. Deriv accepts only these granularities.
TIMEFRAMES: dict[str, int] = {
    "1D": 86400,
    "4H": 14400,
    "1H": 3600,
    "15m": 900,
    "5m": 300,
    "1m": 60,
}

GRANULARITY_TO_NAME: dict[int, str] = {value: name for name, value in TIMEFRAMES.items()}

# Closed bars kept per stream. EMA 200 on the macro frames needs the long tail.
HISTORY_COUNT: dict[int, int] = {
    86400: 500,
    14400: 500,
    3600: 500,
    900: 500,
    300: 400,
    60: 400,
}
MAX_CANDLES = 600

MACRO_TIMEFRAMES: tuple[int, ...] = (86400, 14400, 3600)
ADX_TIMEFRAMES: tuple[int, ...] = (3600, 900)
TRIGGER_TIMEFRAMES: tuple[int, ...] = (900, 300, 60)

EMA_MACRO = 50
EMA_MACRO_SLOW = 200
EMA_PULLBACK = 20
ADX_PERIOD = 14
ADX_THRESHOLD = 25.0
RSI_PERIOD = 14
RSI_LEVEL = 50.0
ATR_PERIOD = 14
SWING_BARS = 12
SL_BUFFER_ATR = 0.5
MAX_SL_ATR = 3.0
TP1_RR = 2.0
TP2_RR = 3.0
COOLDOWN_SECONDS = 60 * 60

# A 15m low (buy) or high (sell) counts as a pullback when it tags EMA 20 or EMA 50.
PULLBACK_LOOKBACK = 6
PULLBACK_NEAR_ATR = 0.5
# The 5m RSI cross may print shortly before the 1m trigger candle.
RSI_CROSS_LOOKBACK_5M = 3
BODY_MIN_RATIO = 0.50
CLOSE_LOCATION_MIN = 0.65

MIN_CLOSED: dict[int, int] = {
    86400: 210,
    14400: 210,
    3600: 210,
    900: 60,
    300: 40,
    60: 40,
}

PING_INTERVAL_SECONDS = 25
HISTORY_TIMEOUT_SECONDS = 30
RECONNECT_MIN_SECONDS = 1
RECONNECT_MAX_SECONDS = 60
HEALTH_HOST = "0.0.0.0"
DEFAULT_HEALTH_PORT = 10000

# Public market-data socket. No API token is sent on this connection.
DERIV_WS_TEMPLATE = "wss://ws.derivws.com/websockets/v3?app_id={app_id}"


@dataclass(frozen=True)
class Settings:
    deriv_app_id: str
    telegram_bot_token: str
    telegram_chat_id: str
    health_host: str
    health_port: int

    @property
    def deriv_ws_url(self) -> str:
        return DERIV_WS_TEMPLATE.format(app_id=self.deriv_app_id)


def _required(name: str) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        return ""
    return value.strip()


def load_settings() -> Settings:
    """Load the three required environment variables.

    DERIV_APP_ID is the public Deriv application id used in the WebSocket URL.
    TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID deliver alerts. A Deriv account
    token is intentionally not read.
    """
    deriv_app_id = _required("DERIV_APP_ID")
    telegram_bot_token = _required("TELEGRAM_BOT_TOKEN")
    telegram_chat_id = _required("TELEGRAM_CHAT_ID")
    missing = [
        name
        for name, value in (
            ("DERIV_APP_ID", deriv_app_id),
            ("TELEGRAM_BOT_TOKEN", telegram_bot_token),
            ("TELEGRAM_CHAT_ID", telegram_chat_id),
        )
        if not value
    ]
    if missing:
        joined = ", ".join(missing)
        raise SystemExit(f"Missing environment variables: {joined}")
    if not deriv_app_id.isdigit():
        raise SystemExit("DERIV_APP_ID must be the numeric Deriv application id")

    raw_port = os.getenv("PORT", str(DEFAULT_HEALTH_PORT)).strip()
    try:
        health_port = int(raw_port)
    except ValueError as exc:
        raise SystemExit("PORT must be an integer") from exc
    if not 1 <= health_port <= 65535:
        raise SystemExit("PORT must be between 1 and 65535")

    return Settings(
        deriv_app_id=deriv_app_id,
        telegram_bot_token=telegram_bot_token,
        telegram_chat_id=telegram_chat_id,
        health_host=HEALTH_HOST,
        health_port=health_port,
    )
