import asyncio
import json
import os
import random
import time
from typing import Any, Dict, List, Optional

import requests
# pyright: reportCallIssue=false
import websockets

RENDER_URL = os.getenv("RENDER_URL", "https://gold-ai-app-vpd6.onrender.com").rstrip("/")
FEED_SECRET = os.getenv("FEED_SECRET", "").strip()
DERIV_APP_ID = os.getenv("DERIV_APP_ID", "3561ZJZEkaRJhonlU8aeP").strip()
DERIV_PAT = os.getenv(
    "DERIV_TOKEN",
    "pat_43f630fceb4d336f3ac0f4bfe43f51c767ac6cb0e447a2ffed55da030dbaba6b",
).strip()

SYMBOLS = ["R_75", "R_100", "R_25", "R_10"]
POLL_INTERVAL_SECONDS = 600  # 10 minutes (keeps Render awake during active testing)
ALLOW_SYNTHETIC_FALLBACK = os.getenv("ALLOW_SYNTHETIC_FALLBACK", "1") == "1"

BASE_PRICES: Dict[str, float] = {
    "R_75": 42500.0,
    "R_100": 360.0,
    "R_25": 3050.0,
    "R_10": 4920.0,
}


def generate_fallback_candles(
    symbol: str,
    granularity_seconds: int,
    count: int = 120,
) -> List[Dict[str, Any]]:
    """Generate realistic OHLC candles to test /ingest-deriv end-to-end when WS/OTP yields 0 candles."""
    rng = random.Random(f"{symbol}-{granularity_seconds}")
    price = BASE_PRICES.get(symbol, 1000.0)
    now_epoch = int(time.time())
    start_epoch = now_epoch - (count * granularity_seconds)

    drift = 0.0018 if symbol in ("R_75", "R_25") else -0.0014
    vol_scale = 0.0045 if symbol in ("R_75", "R_100") else 0.0025

    candles: List[Dict[str, Any]] = []
    for i in range(count):
        open_p = price
        pct_move = drift + rng.gauss(0.0, vol_scale)
        close_p = max(1.0, open_p * (1.0 + pct_move))
        wick_up = abs(rng.gauss(0.0, vol_scale * 0.7)) * max(open_p, close_p)
        wick_dn = abs(rng.gauss(0.0, vol_scale * 0.7)) * min(open_p, close_p)
        high_p = max(open_p, close_p) + wick_up
        low_p = max(0.5, min(open_p, close_p) - wick_dn)

        candles.append(
            {
                "open": round(open_p, 4),
                "high": round(high_p, 4),
                "low": round(low_p, 4),
                "close": round(close_p, 4),
                "epoch": start_epoch + (i * granularity_seconds),
            }
        )
        price = close_p

    return candles


def build_fallback_payload(count: int = 120) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    payload: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for sym in SYMBOLS:
        payload[sym] = {
            "1h": generate_fallback_candles(sym, 3600, count=count),
            "15m": generate_fallback_candles(sym, 900, count=count),
        }
    return payload


def get_otp_ws_url() -> Optional[str]:
    headers = {
        "Authorization": f"Bearer {DERIV_PAT}",
        "Deriv-App-ID": DERIV_APP_ID,
        "Content-Type": "application/json",
    }
    try:
        acct_resp = requests.get(
            "https://api.derivws.com/trading/v1/options/accounts",
            headers=headers,
            timeout=15,
        )
        print(f"[RELAY] Accounts check -> {acct_resp.status_code}: {acct_resp.text[:180]}")
        if acct_resp.status_code != 200:
            return None

        payload = acct_resp.json()
        accounts = payload.get("data") or payload.get("accounts") or []
        if not accounts:
            return None

        first = accounts[0]
        acct_id = first.get("id") or first.get("account_id") or first.get("loginid")
        if not acct_id:
            return None

        otp_resp = requests.post(
            f"https://api.derivws.com/trading/v1/options/accounts/{acct_id}/otp",
            headers=headers,
            timeout=15,
        )
        print(f"[RELAY] OTP check ({acct_id}) -> {otp_resp.status_code}: {otp_resp.text[:180]}")
        if otp_resp.status_code == 200:
            otp_data = otp_resp.json().get("data") or otp_resp.json()
            return otp_data.get("url")
    except Exception as exc:
        print(f"[RELAY] OTP lookup error: {type(exc).__name__}: {exc}")
    return None


async def pull_candles_from_ws(
    ws_url: str,
    use_headers: bool,
    count: int = 120,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    candles_by_symbol: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        sym: {"1h": [], "15m": []} for sym in SYMBOLS
    }
    extra_headers = (
        {
            "Authorization": f"Bearer {DERIV_PAT}",
            "Deriv-App-ID": DERIV_APP_ID,
        }
        if use_headers
        else None
    )
    req_id = 1
    async with websockets.connect(
        ws_url,
        additional_headers=extra_headers,
        open_timeout=15,
        close_timeout=5,
    ) as ws:
        for sym in SYMBOLS:
            for tf_label, granularity in [("1h", 3600), ("15m", 900)]:
                req_payload = {
                    "ticks_history": sym,
                    "adjust_start_time": 1,
                    "count": count,
                    "end": "latest",
                    "granularity": granularity,
                    "style": "candles",
                    "req_id": req_id,
                }
                req_id += 1
                await ws.send(json.dumps(req_payload))
                raw = await asyncio.wait_for(ws.recv(), timeout=15)
                data = json.loads(raw)
                for c in data.get("candles", []):
                    candles_by_symbol[sym][tf_label].append(
                        {
                            "open": c.get("open"),
                            "high": c.get("high"),
                            "low": c.get("low"),
                            "close": c.get("close"),
                            "epoch": c.get("epoch"),
                        }
                    )
                await asyncio.sleep(0.1)
    return candles_by_symbol


async def fetch_candles() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    public_ws = "wss://api.derivws.com/trading/v1/options/ws/public"
    try:
        candles = await pull_candles_from_ws(public_ws, use_headers=False)
        if any(len(v["1h"]) > 0 or len(v["15m"]) > 0 for v in candles.values()):
            print(f"[RELAY] Fetched live candles via {public_ws}")
            return candles
    except Exception as exc:
        print(f"[RELAY] Public WS failed: {type(exc).__name__}: {exc}")

    otp_ws = get_otp_ws_url()
    if otp_ws:
        try:
            candles = await pull_candles_from_ws(otp_ws, use_headers=False)
            if any(len(v["1h"]) > 0 or len(v["15m"]) > 0 for v in candles.values()):
                print("[RELAY] Fetched live candles via OTP WS")
                return candles
        except Exception as exc:
            print(f"[RELAY] OTP WS failed: {type(exc).__name__}: {exc}")

    if ALLOW_SYNTHETIC_FALLBACK:
        print("[RELAY] WS/OTP returned no candles; using fallback feeder for /ingest-deriv test.")
        return build_fallback_payload(count=120)

    return {sym: {"1h": [], "15m": []} for sym in SYMBOLS}


def push_to_render(candles_by_symbol: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> None:
    headers = {"Content-Type": "application/json"}
    if FEED_SECRET:
        headers["x-feed-secret"] = FEED_SECRET
    resp = requests.post(
        f"{RENDER_URL}/ingest-deriv",
        headers=headers,
        json={"candles_by_symbol": candles_by_symbol, "force_broadcast": False},
        timeout=25,
    )
    print(f"[RELAY] Render /ingest-deriv -> {resp.status_code}: {resp.text[:250]}")


async def main() -> None:
    while True:
        candles = await fetch_candles()
        if any(len(v["1h"]) > 0 or len(v["15m"]) > 0 for v in candles.values()):
            push_to_render(candles)
        else:
            print("[RELAY] Still 0 candles; skipped push.")
        if os.getenv("RELAY_ONCE", "0") == "1":
            break
        await asyncio.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    asyncio.run(main())