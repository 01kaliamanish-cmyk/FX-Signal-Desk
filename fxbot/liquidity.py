
"""ICT liquidity detection: equal highs/lows, BSL/SSL pools and sweeps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import atr, pivot_idx


def _timestamp(index, i):
    value = index[i]
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def detect_liquidity(
    df: pd.DataFrame,
    swing_n: int = 3,
    atr_n: int = 14,
    tolerance_atr: float = 0.10,
    min_touches: int = 2,
    lookback: int = 300,
) -> dict:
    """Find equal highs/lows and subsequent liquidity sweeps."""

    empty = {"pools": [], "sweeps": []}

    required = {"high", "low", "close"}
    if df is None or df.empty or not required.issubset(df.columns):
        return empty

    if swing_n < 1 or min_touches < 2:
        return empty

    data = df.tail(max(lookback, 2 * swing_n + 5)).copy()
    offset = len(df) - len(data)

    if len(data) < 2 * swing_n + 5:
        return empty

    highs = data["high"].astype(float).to_numpy()
    lows = data["low"].astype(float).to_numpy()
    closes = data["close"].astype(float).to_numpy()
    atr_values = atr(data, atr_n).to_numpy(dtype=float)

    high_pivots = pivot_idx(highs, swing_n, "max")
    low_pivots = pivot_idx(lows, swing_n, "min")

    events = []

    for p in high_pivots:
        confirmed = p + swing_n
        if confirmed < len(data):
            events.append({
                "side": "BSL",
                "price": float(highs[p]),
                "pivot": p,
                "confirmed": confirmed,
            })

    for p in low_pivots:
        confirmed = p + swing_n
        if confirmed < len(data):
            events.append({
                "side": "SSL",
                "price": float(lows[p]),
                "pivot": p,
                "confirmed": confirmed,
            })

    events.sort(key=lambda x: (x["confirmed"], x["pivot"]))

    clusters = {"BSL": [], "SSL": []}
    pools = []

    for event in events:
        side = event["side"]
        price = event["price"]
        confirmed = event["confirmed"]

        current_atr = atr_values[confirmed]
        if not np.isfinite(current_atr) or current_atr <= 0:
            continue

        tolerance = current_atr * tolerance_atr

        candidates = [
            c for c in clusters[side]
            if abs(c["level"] - price) <= tolerance
        ]

        if candidates:
            cluster = min(
                candidates,
                key=lambda c: abs(c["level"] - price),
            )

            cluster["touches"] += 1
            cluster["last_touch"] = event["pivot"]

            if (
                not cluster["formed"]
                and cluster["touches"] >= min_touches
            ):
                cluster["formed"] = True
                cluster["formed_at"] = confirmed
                cluster["level"] = float(
                    np.mean(cluster["initial_prices"][:min_touches])
                )
                pools.append(cluster)

        else:
            cluster = {
                "side": side,
                "level": price,
                "touches": 1,
                "initial_prices": [price],
                "first_pivot": event["pivot"],
                "last_touch": event["pivot"],
                "formed": False,
                "formed_at": None,
            }
            clusters[side].append(cluster)

        if len(cluster["initial_prices"]) < min_touches:
            cluster["initial_prices"].append(price)

    sweeps = []

    for pool_number, pool in enumerate(pools):
        level = float(pool["level"])
        formed_at = int(pool["formed_at"])
        side = pool["side"]

        for i in range(formed_at + 1, len(data)):
            current_atr = atr_values[i]

            if not np.isfinite(current_atr) or current_atr <= 0:
                continue

            buffer = current_atr * 0.01

            if side == "BSL":
                swept = highs[i] > level + buffer and closes[i] < level
                direction = "SELL"
            else:
                swept = lows[i] < level - buffer and closes[i] > level
                direction = "BUY"

            if swept:
                sweeps.append({
                    "side": side,
                    "direction": direction,
                    "level": level,
                    "pool": pool_number,
                    "time": _timestamp(data.index, i),
                    "index": offset + i,
                    "price": float(
                        highs[i] if side == "BSL" else lows[i]
                    ),
                    "close": float(closes[i]),
                    "reason": (
                        f"{side} swept and price closed back "
                        f"{'below' if side == 'BSL' else 'above'} the pool"
                    ),
                })

    output_pools = []

    for pool_number, pool in enumerate(pools):
        formed_at = int(pool["formed_at"])

        output_pools.append({
            "side": pool["side"],
            "name": (
                "Equal highs / BSL"
                if pool["side"] == "BSL"
                else "Equal lows / SSL"
            ),
            "level": float(pool["level"]),
            "touches": int(pool["touches"]),
            "formed_at": _timestamp(data.index, formed_at),
            "t0": _timestamp(
                data.index,
                pool["first_pivot"],
            ),
            "last_touch": _timestamp(
                data.index,
                pool["last_touch"],
            ),
            "status": (
                "swept"
                if any(s["pool"] == pool_number for s in sweeps)
                else "active"
            ),
        })

    return {
        "pools": output_pools,
        "sweeps": sweeps,
    }
