
"""Smart-money zones: FVGs, structure-confirmed order blocks, dealing range,
daily/weekly/midnight opens and moving averages.

Order blocks require a confirmed swing break (BOS) and displacement.
Zone status is evaluated using closed candles only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import atr, pivot_idx, sma
from .sessions import NY


def _iso(df, i):
    return pd.Timestamp(df.index[int(i)]).isoformat()


def find_fvgs(
    df: pd.DataFrame,
    lookback: int = 160,
    min_atr: float = 0.15,
    disp: float = 0.5,
    keep: int = 8,
    max_dist_atr: float = 15.0,
) -> list[dict]:
    """Three-candle FVGs with a displacement middle candle."""
    if df is None or len(df) < 20:
        return []

    o, h, l, c = (
        df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")
    )
    a = atr(df).to_numpy()
    n = len(df)
    price, a_now = c[-1], a[-1]

    if not np.isfinite(a_now) or a_now <= 0:
        return []

    out = []

    for i in range(max(2, n - lookback), n):
        ai = a[i - 1]
        if not np.isfinite(ai) or ai <= 0:
            continue

        if abs(c[i - 1] - o[i - 1]) < disp * ai:
            continue

        if l[i] > h[i - 2] and c[i - 1] > o[i - 1]:
            side, bottom, top = 1, h[i - 2], l[i]
        elif h[i] < l[i - 2] and c[i - 1] < o[i - 1]:
            side, bottom, top = -1, h[i], l[i - 2]
        else:
            continue

        if top - bottom < min_atr * ai:
            continue

        status = "fresh"
        dead = False
        for j in range(i + 1, n):
            if side == 1:
                if c[j] < bottom:
                    dead = True
                    break
                if l[j] <= top:
                    status = "tested"
            else:
                if c[j] > top:
                    dead = True
                    break
                if h[j] >= bottom:
                    status = "tested"

        if dead:
            continue

        mid = (top + bottom) / 2
        distance = abs(mid - price)

        if distance > max_dist_atr * a_now:
            continue

        out.append({
            "kind": "FVG",
            "side": side,
            "top": float(top),
            "bottom": float(bottom),
            "status": status,
            "t0": _iso(df, i - 2),
            "dist": float(distance),
        })

    out.sort(key=lambda z: z["dist"])
    return out[:keep]


def _ob_status(side, top, bottom, start, h, l, c):
    """Track mitigation after the order block has formed."""
    status = "fresh"

    for j in range(start + 1, len(c)):
        if side == 1:
            # A close through the bottom invalidates a bullish block.
            if c[j] < bottom:
                return "invalidated"

            if l[j] <= bottom:
                status = "fully mitigated"
            elif l[j] <= top and status == "fresh":
                status = "partially mitigated"

        else:
            # A close through the top invalidates a bearish block.
            if c[j] > top:
                return "invalidated"

            if h[j] >= top:
                status = "fully mitigated"
            elif h[j] >= bottom and status == "fresh":
                status = "partially mitigated"

    return status


def find_obs(
    df: pd.DataFrame,
    lookback: int = 160,
    disp: float = 1.3,
    keep: int = 5,
    max_dist_atr: float = 15.0,
    swing_n: int = 3,
    max_ob_search: int = 12,
) -> list[dict]:
    """Find order blocks confirmed by a break of a confirmed swing.

    Bullish OB:
      1. A confirmed swing high exists.
      2. A bullish displacement candle closes above that swing.
      3. The last bearish candle before displacement is the OB.

    Bearish OB is the inverse.

    A pivot is only used after its right-hand confirmation candles have closed.
    """
    if df is None or len(df) < max(40, 2 * swing_n + 10):
        return []

    o, h, l, c = (
        df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")
    )
    a = atr(df).to_numpy()
    n = len(df)

    price, a_now = c[-1], a[-1]
    if not np.isfinite(a_now) or a_now <= 0:
        return []

    # These are pivot locations. A pivot at p is only confirmed at p+swing_n.
    swing_highs = pivot_idx(h, swing_n, "max")
    swing_lows = pivot_idx(l, swing_n, "min")

    out = []
    first = max(2 * swing_n + 2, n - lookback)

    for k in range(first, n):
        ak = a[k - 1]
        if not np.isfinite(ak) or ak <= 0:
            continue

        body = abs(c[k] - o[k])
        if body < disp * ak:
            continue

        bullish_displacement = c[k] > o[k]
        bearish_displacement = c[k] < o[k]

        if not bullish_displacement and not bearish_displacement:
            continue

        if bullish_displacement:
            # Only use swing highs confirmed before this displacement candle.
            eligible = [p for p in swing_highs if p + swing_n < k]
            if not eligible:
                continue

            pivot = eligible[-1]
            bos_level = float(h[pivot])

            # The displacement candle must close through the swing high.
            if c[k] <= bos_level:
                continue

            side = 1
            opposing = lambda j: c[j] < o[j]

        else:
            eligible = [p for p in swing_lows if p + swing_n < k]
            if not eligible:
                continue

            pivot = eligible[-1]
            bos_level = float(l[pivot])

            if c[k] >= bos_level:
                continue

            side = -1
            opposing = lambda j: c[j] > o[j]

        # Find the last opposing candle before the BOS displacement.
        ob_index = None
        search_start = max(first, k - max_ob_search)

        for j in range(k - 1, search_start - 1, -1):
            if opposing(j):
                ob_index = j
                break

        if ob_index is None:
            continue

        bottom = float(l[ob_index])
        top = float(h[ob_index])

        if not np.isfinite(top) or not np.isfinite(bottom) or top <= bottom:
            continue

        status = _ob_status(side, top, bottom, k, h, l, c)

        # Invalidated blocks are not active dashboard zones.
        if status == "invalidated":
            continue

        mid = (top + bottom) / 2
        distance = abs(mid - price)

        if distance > max_dist_atr * a_now:
            continue

        out.append({
            "kind": "OB",
            "side": side,
            "top": top,
            "bottom": bottom,
            "status": status,
            "t0": _iso(df, ob_index),
            "dist": float(distance),
            "bos_level": bos_level,
            "bos_time": _iso(df, k),
            "displacement_time": _iso(df, k),
            "swing_time": _iso(df, pivot),
        })

    # Remove duplicate blocks formed by repeated breaks of the same zone.
    unique = {}
    for zone in out:
        key = (
            zone["side"],
            round(zone["top"], 8),
            round(zone["bottom"], 8),
            zone["t0"],
        )
        unique[key] = zone

    result = list(unique.values())
    result.sort(key=lambda z: z["dist"])
    return result[:keep]


def dealing_range(df: pd.DataFrame, n: int = 4, lookback: int = 150):
    """Latest confirmed swing range and its equilibrium."""
    if df is None or len(df) < 2 * n + 5:
        return None

    d = df.iloc[-lookback:]
    hi_i = pivot_idx(d["high"].to_numpy(), n, "max")
    lo_i = pivot_idx(d["low"].to_numpy(), n, "min")

    if not hi_i or not lo_i:
        return None

    hi = float(d["high"].iloc[hi_i[-1]])
    lo = float(d["low"].iloc[lo_i[-1]])

    if hi <= lo:
        return None

    eq = (hi + lo) / 2
    price = float(df["close"].iloc[-1])
    t0 = d.index[min(hi_i[-1], lo_i[-1])].isoformat()

    return {
        "hi": hi,
        "lo": lo,
        "eq": eq,
        "zone": "premium" if price > eq else "discount",
        "t0": t0,
    }


def open_levels(df: pd.DataFrame) -> list[dict]:
    """Daily, midnight and weekly opens using New York time."""
    if df is None or df.empty:
        return []

    idx = df.index
    if idx.tz is None:
        raise ValueError("open_levels requires timezone-aware candle timestamps")

    ny = idx.tz_convert(NY)
    shifted = ny + pd.Timedelta(hours=7)
    out = []

    day = np.asarray(shifted.normalize() == shifted.normalize()[-1])
    i = int(day.argmax())

    out.append({
        "name": "Daily Open",
        "price": float(df["open"].iloc[i]),
        "kind": "open",
        "t0": _iso(df, i),
    })

    cal = np.asarray(ny.normalize() == ny.normalize()[-1])
    j = int(cal.argmax())

    if ny[j].hour == 0 and ny[j].minute == 0:
        out.append({
            "name": "Midnight Open",
            "price": float(df["open"].iloc[j]),
            "kind": "open",
            "t0": _iso(df, j),
        })

    wk = shifted.tz_localize(None).to_period("W-SUN")
    w = np.asarray(wk == wk[-1])
    k = int(w.argmax())

    out.append({
        "name": "Weekly Open",
        "price": float(df["open"].iloc[k]),
        "kind": "open",
        "t0": _iso(df, k),
    })

    return out


def sma_values(df: pd.DataFrame, periods=(50, 100, 200)) -> dict:
    c = df["close"]
    out = {}

    for p in periods:
        v = sma(c, p).iloc[-1] if len(df) >= p else np.nan
        out[p] = None if np.isnan(v) else float(v)

    return out


def sma_series(df: pd.DataFrame, n_last: int, periods=(50, 100, 200), dec: int = 5) -> dict:
    c = df["close"]
    out = {}

    for p in periods:
        s = sma(c, p).iloc[-n_last:]
        out[str(p)] = [
            None if np.isnan(v) else round(float(v), dec + 1)
            for v in s
        ]

    return out
