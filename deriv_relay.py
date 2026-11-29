import asyncio
import json
import os
import time
from typing import Dict, List

import requests
import websockets

RENDER_URL = os.getenv("RENDER_URL", "https://gold-ai-app-vpd6.onrender.com").rstrip("/")
FEED_SECRET = os.getenv("FEED_SECRET", "").strip()
DERIV_WS_URL = "wss://ws.derivws.com/websockets/v3?app_id=1089"
SYMBOLS = ["R_75", "R_100", "R_25", "R_10"]
INTERVAL_SECONDS = 300  # Push every 5 minutes


async def pull_deriv_candles(count: int = 120) -> Dict[str, Dict[str, List[dict]]]:
    data_out: Dict[str, Dict[str, List[dict]]] = {sym: {"1h": [], "15m": []} for sym in SYMBOLS}
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }
    req_id = 1

    async with websockets.connect(DERIV_WS_URL, additional_headers=headers, open_timeout=20) as ws:
        for sym in SYMBOLS:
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
                raw = await asyncio.wait_for(ws.recv(), timeout=20)
                msg = json.loads(raw)
                if "error" in msg:
                    print(f"[WARN] {sym} ({tf_label}): {msg['error']}")
                else:
                    candles = msg.get("candles", [])
                    data_out[sym][tf_label] = candles
                    print(f"[OK] Pulled {len(candles)} candles for {sym} ({tf_label})")
                await asyncio.sleep(0.2)

    return data_out


def push_to_render(candles_by_symbol: Dict[str, Dict[str, List[dict]]]) -> None:
    url = f"{RENDER_URL}/ingest-deriv"
    req_headers = {"Content-Type": "application/json"}
    if FEED_SECRET:
        req_headers["x-feed-secret"] = FEED_SECRET

    resp = requests.post(
        url,
        json={"candles_by_symbol": candles_by_symbol, "force_broadcast": False},
        headers=req_headers,
        timeout=25,
    )
    print(f"[RELAY] POST {url} -> HTTP {resp.status_code}: {resp.text[:160]}")


async def relay_loop(run_once: bool = False) -> None:
    while True:
        try:
            candles = await pull_deriv_candles(count=120)
            push_to_render(candles)
        except Exception as exc:
            print(f"[ERROR] Relay cycle failed: {type(exc).__name__}: {exc}")

        if run_once:
            break
        await asyncio.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    once = "--once" in os.sys.argv
    print(f"Starting Deriv Relay -> {RENDER_URL} (once={once}, ts={int(time.time())})")
    asyncio.run(relay_loop(run_once=once))