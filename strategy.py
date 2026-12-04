"""Multi-timeframe sniper for Deriv synthetic indices.

Buy only when 1D, 4H, and 1H are all in an EMA uptrend, 1H and 15m ADX are
both above 25, price has pulled back to the 15m EMA 20/50 band, and the
closed 5m and 1m candles confirm with momentum, an RSI 50 cross, and rising
ATR. Sells are the exact mirror. Stops sit beyond the 15m swing plus an ATR
buffer. Targets are 2R and 3R. Nothing here submits an order.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from config import (
    ADX_PERIOD,
    ADX_THRESHOLD,
    ATR_PERIOD,
    BODY_MIN_RATIO,
    CLOSE_LOCATION_MIN,
    COOLDOWN_SECONDS,
    EMA_MACRO,
    EMA_MACRO_SLOW,
    EMA_PULLBACK,
    MACRO_TIMEFRAMES,
    MAX_SL_ATR,
    MIN_CLOSED,
    PULLBACK_LOOKBACK,
    PULLBACK_NEAR_ATR,
    RSI_CROSS_LOOKBACK_5M,
    RSI_LEVEL,
    RSI_PERIOD,
    SL_BUFFER_ATR,
    SWING_BARS,
    TP1_RR,
    TP2_RR,
)
from deriv_client import Candle

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Signal:
    symbol: str
    side: str
    entry: float
    stop_loss: float
    tp1: float
    tp2: float
    adx_1h: float
    adx_15m: float
    sl_atr: float
    candle_epoch: int
    pip_size: int

    def markdown(self) -> str:
        icon = "🟢" if self.side == "BUY" else "🔴"
        trend = "bullish" if self.side == "BUY" else "bearish"
        entry = _fmt(self.entry, self.pip_size)
        stop = _fmt(self.stop_loss, self.pip_size)
        tp1 = _fmt(self.tp1, self.pip_size)
        tp2 = _fmt(self.tp2, self.pip_size)
        return (
            f"{icon} *{self.side}* `{self.symbol}`\n"
            "\n"
            f"*Entry:* `{entry}`\n"
            f"*Dynamic SL:* `{stop}`\n"
            f"*TP1 (1:2):* `{tp1}`\n"
            f"*TP2 (1:3):* `{tp2}`\n"
            "\n"
            "*Timeframe Confluence*\n"
            f"• 1D / 4H / 1H: {trend} ({_macro_phrase(self.side)})\n"
            f"• ADX 1H `{self.adx_1h:.1f}` · ADX 15m `{self.adx_15m:.1f}` (min 25)\n"
            "• 15m pullback near EMA 20 / EMA 50\n"
            "• 5m + 1m momentum rejection, RSI(14) cross 50, rising ATR(14)\n"
            f"• Stop distance `{self.sl_atr:.2f}` x ATR(14) (max 3.00)\n"
        )


def _macro_phrase(side: str) -> str:
    if side == "BUY":
        return "close above EMA 50, EMA 50 > EMA 200"
    return "close below EMA 50, EMA 50 < EMA 200"


def _fmt(value: float, pip_size: int) -> str:
    digits = pip_size if pip_size > 0 else 2
    return f"{value:.{digits}f}"


def ema_series(values: list[float], period: int) -> list[float | None]:
    """SMA-seeded exponential moving average, aligned to `values`."""
    out: list[float | None] = [None] * len(values)
    if period <= 0 or len(values) < period:
        return out
    seed = sum(values[:period]) / period
    out[period - 1] = seed
    weight = 2.0 / (period + 1.0)
    previous = seed
    for index in range(period, len(values)):
        previous = values[index] * weight + previous * (1.0 - weight)
        out[index] = previous
    return out


def rsi_series(values: list[float], period: int) -> list[float | None]:
    """Wilder RSI, aligned to `values`."""
    out: list[float | None] = [None] * len(values)
    if period <= 0 or len(values) <= period:
        return out
    gains: list[float] = []
    losses: list[float] = []
    for index in range(1, len(values)):
        change = values[index] - values[index - 1]
        gains.append(change if change > 0 else 0.0)
        losses.append(-change if change < 0 else 0.0)
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    out[period] = _rsi_value(avg_gain, avg_loss)
    for offset, (gain, loss) in enumerate(
        zip(gains[period:], losses[period:]),
        start=period,
    ):
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        out[offset + 1] = _rsi_value(avg_gain, avg_loss)
    return out


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    relative = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + relative))


def atr_series(candles: list[Candle], period: int) -> list[float | None]:
    """Wilder ATR, aligned to `candles`."""
    out: list[float | None] = [None] * len(candles)
    if period <= 0 or len(candles) <= period:
        return out
    ranges: list[float] = []
    for index in range(1, len(candles)):
        high = candles[index].high
        low = candles[index].low
        previous_close = candles[index - 1].close
        ranges.append(
            max(high - low, abs(high - previous_close), abs(low - previous_close))
        )
    atr = sum(ranges[:period]) / period
    out[period] = atr
    for offset, true_range in enumerate(ranges[period:], start=period + 1):
        atr = (atr * (period - 1) + true_range) / period
        out[offset] = atr
    return out


def adx_value(candles: list[Candle], period: int) -> float | None:
    """Last Wilder ADX value, or None when the series is too short."""
    if period <= 0 or len(candles) < (2 * period) + 1:
        return None
    true_ranges: list[float] = []
    plus_dm: list[float] = []
    minus_dm: list[float] = []
    for index in range(1, len(candles)):
        high = candles[index].high
        low = candles[index].low
        previous = candles[index - 1]
        true_ranges.append(
            max(
                high - low,
                abs(high - previous.close),
                abs(low - previous.close),
            )
        )
        up_move = high - previous.high
        down_move = previous.low - low
        plus_dm.append(up_move if up_move > down_move and up_move > 0 else 0.0)
        minus_dm.append(down_move if down_move > up_move and down_move > 0 else 0.0)

    smooth_tr = sum(true_ranges[:period])
    smooth_plus = sum(plus_dm[:period])
    smooth_minus = sum(minus_dm[:period])
    dx_values = [_dx(smooth_tr, smooth_plus, smooth_minus)]
    for index in range(period, len(true_ranges)):
        smooth_tr = smooth_tr - (smooth_tr / period) + true_ranges[index]
        smooth_plus = smooth_plus - (smooth_plus / period) + plus_dm[index]
        smooth_minus = smooth_minus - (smooth_minus / period) + minus_dm[index]
        dx_values.append(_dx(smooth_tr, smooth_plus, smooth_minus))
    if len(dx_values) < period:
        return None
    adx = sum(dx_values[:period]) / period
    for dx in dx_values[period:]:
        adx = ((adx * (period - 1)) + dx) / period
    return adx


def _dx(smooth_tr: float, smooth_plus: float, smooth_minus: float) -> float:
    if smooth_tr <= 0:
        return 0.0
    plus_di = 100.0 * smooth_plus / smooth_tr
    minus_di = 100.0 * smooth_minus / smooth_tr
    total = plus_di + minus_di
    if total <= 0:
        return 0.0
    return 100.0 * abs(plus_di - minus_di) / total


def momentum_candle(candle: Candle, side: str) -> bool:
    """Directional impulse: a wide body that closes near the extreme."""
    span = candle.high - candle.low
    if span <= 0:
        return False
    body = abs(candle.close - candle.open)
    if body < BODY_MIN_RATIO * span:
        return False
    if side == "BUY":
        if candle.close <= candle.open:
            return False
        return (candle.close - candle.low) / span >= CLOSE_LOCATION_MIN
    if candle.close >= candle.open:
        return False
    return (candle.high - candle.close) / span >= CLOSE_LOCATION_MIN


def dynamic_targets(
    side: str,
    entry: float,
    candles_15m: list[Candle],
    atr: float,
) -> tuple[float, float, float] | None:
    """Swing stop plus 0.5 ATR, then 1:2 and 1:3 targets.

    Returns None when the stop is on the wrong side of entry or the distance
    is wider than 3 ATR.
    """
    if atr <= 0 or len(candles_15m) < SWING_BARS:
        return None
    window = candles_15m[-SWING_BARS:]
    buffer = SL_BUFFER_ATR * atr
    if side == "BUY":
        stop = min(candle.low for candle in window) - buffer
        risk = entry - stop
    else:
        stop = max(candle.high for candle in window) + buffer
        risk = stop - entry
    if risk <= 0 or risk > MAX_SL_ATR * atr:
        return None
    if side == "BUY":
        return stop, entry + (TP1_RR * risk), entry + (TP2_RR * risk)
    return stop, entry - (TP1_RR * risk), entry - (TP2_RR * risk)


class SniperEngine:
    """Evaluate closed books and remember per-symbol alert locks."""

    def __init__(self) -> None:
        self._last_alert: dict[str, float] = {}
        self._locked_epoch: dict[str, int] = {}
        self._warnings: set[str] = set()

    def in_cooldown(self, symbol: str, now: float | None = None) -> bool:
        previous = self._last_alert.get(symbol)
        if previous is None:
            return False
        clock = time.monotonic() if now is None else now
        return (clock - previous) < COOLDOWN_SECONDS

    def commit(self, signal: Signal, now: float | None = None) -> None:
        self._last_alert[signal.symbol] = time.monotonic() if now is None else now
        self._locked_epoch[signal.symbol] = signal.candle_epoch

    def evaluate(
        self,
        symbol: str,
        books: dict[int, list[Candle]],
        pip_size: int = 2,
        now: float | None = None,
    ) -> Signal | None:
        minute = books.get(60) or []
        if not minute:
            return None
        candle_epoch = minute[-1].epoch
        if self._locked_epoch.get(symbol) == candle_epoch:
            return None
        if self.in_cooldown(symbol, now):
            return None
        if not self._books_ready(symbol, books):
            return None

        side = self._macro_side(books)
        if side is None:
            return None

        adx_1h = adx_value(books[3600], ADX_PERIOD)
        adx_15m = adx_value(books[900], ADX_PERIOD)
        if adx_1h is None or adx_15m is None:
            return None
        if adx_1h <= ADX_THRESHOLD or adx_15m <= ADX_THRESHOLD:
            logger.debug(
                "%s flat market ADX 1H %.1f 15m %.1f",
                symbol,
                adx_1h,
                adx_15m,
            )
            return None

        if not self._pullback(books[900], side):
            return None
        if not self._trigger(books[300], side, recent_cross=True):
            return None
        if not self._trigger(books[60], side, recent_cross=False):
            return None

        atrs = atr_series(books[900], ATR_PERIOD)
        atr = atrs[-1]
        if atr is None:
            return None
        entry = minute[-1].close
        targets = dynamic_targets(side, entry, books[900], atr)
        if targets is None:
            preview = self._stop_distance(side, entry, books[900], atr)
            if preview is not None and preview > MAX_SL_ATR:
                logger.info(
                    "Discard %s %s: SL distance %.2f ATR exceeds %.1f ATR",
                    symbol,
                    side,
                    preview,
                    MAX_SL_ATR,
                )
            return None
        stop, tp1, tp2 = targets
        risk = abs(entry - stop)
        return Signal(
            symbol=symbol,
            side=side,
            entry=entry,
            stop_loss=stop,
            tp1=tp1,
            tp2=tp2,
            adx_1h=adx_1h,
            adx_15m=adx_15m,
            sl_atr=risk / atr,
            candle_epoch=candle_epoch,
            pip_size=pip_size,
        )

    def _books_ready(self, symbol: str, books: dict[int, list[Candle]]) -> bool:
        for gran, minimum in MIN_CLOSED.items():
            rows = books.get(gran) or []
            if len(rows) < minimum:
                key = f"{symbol}:{gran}"
                if key not in self._warnings:
                    self._warnings.add(key)
                    logger.warning(
                        "%s %s has %d closed candles; need %d before signals",
                        symbol,
                        gran,
                        len(rows),
                        minimum,
                    )
                return False
        return True

    def _macro_side(self, books: dict[int, list[Candle]]) -> str | None:
        sides: list[str] = []
        for gran in MACRO_TIMEFRAMES:
            candles = books[gran]
            closes = [candle.close for candle in candles]
            ema_fast = ema_series(closes, EMA_MACRO)
            ema_slow = ema_series(closes, EMA_MACRO_SLOW)
            fast = ema_fast[-1]
            slow = ema_slow[-1]
            if fast is None or slow is None:
                return None
            close = closes[-1]
            if close > fast and fast > slow:
                sides.append("BUY")
            elif close < fast and fast < slow:
                sides.append("SELL")
            else:
                return None
        if len(sides) == len(MACRO_TIMEFRAMES) and len(set(sides)) == 1:
            return sides[0]
        return None

    def _pullback(self, candles: list[Candle], side: str) -> bool:
        closes = [candle.close for candle in candles]
        ema_fast = ema_series(closes, EMA_PULLBACK)
        ema_mid = ema_series(closes, EMA_MACRO)
        atrs = atr_series(candles, ATR_PERIOD)
        if ema_fast[-1] is None or ema_mid[-1] is None or atrs[-1] is None:
            return False
        if side == "BUY" and closes[-1] <= ema_fast[-1]:
            return False
        if side == "SELL" and closes[-1] >= ema_fast[-1]:
            return False
        start = max(0, len(candles) - PULLBACK_LOOKBACK)
        for index in range(start, len(candles)):
            fast = ema_fast[index]
            mid = ema_mid[index]
            atr = atrs[index]
            if fast is None or mid is None or atr is None or atr <= 0:
                continue
            band = PULLBACK_NEAR_ATR * atr
            if side == "BUY":
                distance = min(
                    abs(candles[index].low - fast),
                    abs(candles[index].low - mid),
                )
            else:
                distance = min(
                    abs(candles[index].high - fast),
                    abs(candles[index].high - mid),
                )
            if distance <= band:
                return True
        return False

    def _trigger(self, candles: list[Candle], side: str, recent_cross: bool) -> bool:
        if not candles or not momentum_candle(candles[-1], side):
            return False
        closes = [candle.close for candle in candles]
        rsi = [value for value in rsi_series(closes, RSI_PERIOD) if value is not None]
        atrs = atr_series(candles, ATR_PERIOD)
        if len(rsi) < 2 or atrs[-1] is None or atrs[-2] is None:
            return False
        if not atrs[-1] > atrs[-2]:
            return False
        if recent_cross:
            return _rsi_crossed_recently(rsi, side, RSI_CROSS_LOOKBACK_5M)
        return _rsi_crossed(rsi[-2], rsi[-1], side)

    def _stop_distance(
        self,
        side: str,
        entry: float,
        candles_15m: list[Candle],
        atr: float,
    ) -> float | None:
        if atr <= 0 or len(candles_15m) < SWING_BARS:
            return None
        window = candles_15m[-SWING_BARS:]
        buffer = SL_BUFFER_ATR * atr
        if side == "BUY":
            risk = entry - (min(candle.low for candle in window) - buffer)
        else:
            risk = (max(candle.high for candle in window) + buffer) - entry
        if risk <= 0:
            return None
        return risk / atr


def _rsi_crossed(previous: float, current: float, side: str) -> bool:
    if side == "BUY":
        return previous <= RSI_LEVEL < current
    return previous >= RSI_LEVEL > current


def _rsi_crossed_recently(values: list[float], side: str, lookback: int) -> bool:
    window = values[-(lookback + 1) :]
    if len(window) < 2:
        return False
    latest = values[-1]
    if side == "BUY" and latest <= RSI_LEVEL:
        return False
    if side == "SELL" and latest >= RSI_LEVEL:
        return False
    pairs = zip(window, window[1:])
    return any(_rsi_crossed(previous, current, side) for previous, current in pairs)
