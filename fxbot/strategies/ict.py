
"""ICT / smart-money strategy:
liquidity sweep -> MSS -> displacement -> FVG + Order Block confluence.

Signals use closed candles only. The Order Block is the last opposing
candle between the sweep and the displacement candle.
"""
from __future__ import annotations

import numpy as np

from ..indicators import atr, ema, swing_points
from ..regime import regime_series
from ..sessions import day_levels, killzone_mask, session_labels
from .base import Signal, Strategy


def find_order_block(side, sweep_bar, displacement_bar, o, h, l, c):
    """Return the last opposing candle's zone, or None if none is found."""

    for j in range(displacement_bar - 1, sweep_bar, -1):
        bullish = c[j] > o[j]
        bearish = c[j] < o[j]

        if side == -1 and bullish:
            return float(l[j]), float(h[j]), j

        if side == 1 and bearish:
            return float(l[j]), float(h[j]), j

    return None


def fvg_zone(side, i, h, l):
    """Return the three-candle FVG zone ending at candle i."""

    if i < 2:
        return None

    if side == -1:
        # Bearish FVG: current high below the low two candles earlier.
        if h[i] < l[i - 2]:
            return float(h[i]), float(l[i - 2])

    else:
        # Bullish FVG: current low above the high two candles earlier.
        if l[i] > h[i - 2]:
            return float(h[i - 2]), float(l[i])

    return None


def ob_fvg_overlap(ob, fvg):
    """Return the shared OB/FVG price zone, or None."""

    if ob is None or fvg is None:
        return None

    low = max(ob[0], fvg[0])
    high = min(ob[1], fvg[1])

    if low >= high:
        return None

    return low, high


class ICT(Strategy):
    name = "ict"
    label = "ICT sweep + MSS + FVG + OB"
    family = "ict"
    style = "scalp"
    summary = (
        "Liquidity sweep, structural MSS, displacement, "
        "Fair Value Gap and Order Block confluence."
    )
    requires = ("OHLC candles", "sessions (New York time)")

    PRESETS = {
        "scalp": dict(
            interval="15m",
            rr=2.0,
            max_bars=8,
            disp_atr=0.9,
            kz=True,
            expiry=6,
            sl_buf=0.15,
            swing_n=3,
            mss_lookback=12,
            cooldown=8,
            bias_ema=None,
            levels=(
                "asia_h", "asia_l", "pd_h", "pd_l",
                "swing_h", "swing_l"
            ),
        ),
        "swing": dict(
            interval="4h",
            rr=3.0,
            max_bars=6,
            disp_atr=1.0,
            kz=False,
            expiry=8,
            sl_buf=0.2,
            swing_n=4,
            mss_lookback=20,
            cooldown=6,
            bias_ema=50,
            levels=("pd_h", "pd_l", "swing_h", "swing_l"),
        ),
    }

    def generate(self, df, symbol):
        p = self.preset
        n = len(df)

        if n < 80:
            return []

        o, h, l, c = (
            df[k].to_numpy(dtype=float)
            for k in ("open", "high", "low", "close")
        )

        a = atr(df).to_numpy(dtype=float)

        lv = day_levels(df)
        lv["swing_h"], lv["swing_l"] = swing_points(
            df, p["swing_n"]
        )

        levels = {
            key: lv[key].to_numpy(dtype=float)
            for key in p["levels"]
        }

        kz = (
            killzone_mask(df.index)
            if p["kz"]
            else np.ones(n, dtype=bool)
        )

        bias = (
            ema(df["close"], p["bias_ema"]).to_numpy(dtype=float)
            if p["bias_ema"]
            else None
        )

        sess = session_labels(df.index)
        reg = regime_series(df)

        sigs: list[Signal] = []
        pending = None
        last_signal = -10**9

        for i in range(60, n):
            if not np.isfinite(a[i]) or a[i] <= 0:
                continue

            # Expire an old sweep if its setup did not develop in time.
            if pending is not None:
                if i - pending["bar"] > p["max_bars"]:
                    pending = None

            # 1. Detect a liquidity sweep and reclaim.
            if (
                pending is None
                and kz[i]
                and i - last_signal > p["cooldown"]
            ):
                for name, arr in levels.items():
                    level = arr[i]

                    if not np.isfinite(level):
                        continue

                    # Buy-side liquidity swept and reclaimed: bearish idea.
                    if (
                        name.endswith("_h")
                        and h[i] > level > c[i]
                        and (bias is None or c[i] < bias[i])
                    ):
                        pending = {
                            "side": -1,
                            "bar": i,
                            "level": name,
                            "price": float(level),
                        }
                        break

                    # Sell-side liquidity swept and reclaimed: bullish idea.
                    if (
                        name.endswith("_l")
                        and l[i] < level < c[i]
                        and (bias is None or c[i] > bias[i])
                    ):
                        pending = {
                            "side": 1,
                            "bar": i,
                            "level": name,
                            "price": float(level),
                        }
                        break

            if pending is None:
                continue

            sweep = pending["bar"]
            side = pending["side"]
            displacement = i - 1

            # Need enough candles between the sweep and displacement.
            if displacement <= sweep:
                continue

            # 2. Define the pre-sweep structure.
            lookback_start = max(0, sweep - p["mss_lookback"])

            if sweep - lookback_start < 5:
                continue

            # 3. Check displacement and structural MSS.
            body = (
                o[displacement] - c[displacement]
                if side == -1
                else c[displacement] - o[displacement]
            )

            if body < p["disp_atr"] * a[displacement]:
                continue

            if side == -1:
                structure_level = np.min(
                    l[lookback_start:sweep]
                )
                mss = c[displacement] < structure_level
            else:
                structure_level = np.max(
                    h[lookback_start:sweep]
                )
                mss = c[displacement] > structure_level

            if not mss:
                continue

            # 4. Find the FVG formed by the three-candle pattern.
            fvg = fvg_zone(side, i, h, l)

            if fvg is None:
                continue

            # 5. Find the last opposing candle before displacement.
            ob = find_order_block(
                side, sweep, displacement, o, h, l, c
            )

            if ob is None:
                continue

            # 6. Require actual price overlap between the OB and FVG.
            overlap = ob_fvg_overlap(ob, fvg)

            if overlap is None:
                continue

            entry = (overlap[0] + overlap[1]) / 2.0

            # Stop beyond the sweep extreme.
            if side == -1:
                slp = (
                    np.max(h[sweep:i + 1])
                    + p["sl_buf"] * a[i]
                )
                risk = slp - entry

                valid_entry = entry > c[i]
                tp = entry - p["rr"] * risk

            else:
                slp = (
                    np.min(l[sweep:i + 1])
                    - p["sl_buf"] * a[i]
                )
                risk = entry - slp

                valid_entry = entry < c[i]
                tp = entry + p["rr"] * risk

            if not valid_entry:
                continue

            if not (0.3 * a[i] <= risk <= 4.0 * a[i]):
                continue

            direction = "short" if side == -1 else "long"

            reason = (
                f"{pending['level']} sweep -> MSS -> displacement "
                f"-> FVG + OB overlap ({direction}); "
                f"OB candle {df.index[ob[2]]}"
            )

            invalidation = (
                "Invalid if price closes above the sweep high "
                "before the limit fills"
                if side == -1
                else "Invalid if price closes below the sweep low "
                     "before the limit fills"
            )

            sigs.append(
                Signal(
                    i,
                    df.index[i],
                    symbol,
                    self.name,
                    self.mode,
                    side,
                    entry,
                    slp,
                    tp,
                    p["rr"],
                    "limit",
                    p["expiry"],
                    reason,
                    sess[i],
                    self.family,
                    p["interval"],
                    str(reg[i]),
                    invalidation,
                )
            )

            last_signal = i
            pending = None

        return sigs
