
"""Multi-timeframe workflow: 1h plans, 15m confirms, 5m executes, 1m optional precision.

    plan()      1h  -> trend, regime, swing levels and directional bias
    setups()    15m -> fresh valid strategy setups
    execute()   5m  -> entry confirmation, stop refinement and invalidation
    evaluate()  all -> bias -> setup -> trigger -> risk -> final signal

    Pass only CLOSED candles. WAIT and NO TRADE are valid answers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import trend_state
from .backtest import pip_size
from .confluence import combine
from .config import load as load_config, enabled_strategies, spread_pips
from .indicators import atr, pivot_idx
from .news import upcoming_high
from .regime import current_regime
from .risk import dedupe, invalidated, position_size, validate
from .sessions import session_labels
from .strategies import STRATEGIES, FAMILIES


BAR_MIN_WF = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "4h": 240, "1d": 1440
}

NEUTRAL_OK = {"mean_reversion", "price_action", "ict"}
MIN_BARS = {"plan": 260, "setup": 300, "execute": 40}
WINDOW = 1500


def _dec(symbol: str) -> int:
    p = pip_size(symbol)
    return 3 if p == 0.01 else 2 if p == 0.1 else 5


# ------------------------------------------------------------------
# 1. PLAN (1h)
# ------------------------------------------------------------------


def plan(df: pd.DataFrame, symbol: str) -> dict:
    """1H ICT planning: market structure, BOS/CHoCH and premium/discount."""

    empty = dict(
        bias="NO TRADE",
        trend=None,
        regime=None,
        levels=[],
        reasons=["not enough 1h candles to plan"],
        structure=None,
        structure_bias="NEUTRAL",
        premium_discount=None,
        dealing_range=None,
        bos=None,
        choch=None,
    )

    if df is None or len(df) < MIN_BARS["plan"]:
        return empty

    tr, rg = trend_state(df), current_regime(df)
    a = float(atr(df).iloc[-1])
    price = float(df["close"].iloc[-1])

    if not np.isfinite(a) or a <= 0 or not np.isfinite(price):
        return empty

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)

    # Only confirmed pivots are used.
    hi = pivot_idx(highs, 3, "max")
    lo = pivot_idx(lows, 3, "min")

    hi = [int(i) for i in hi if i < len(df) - 3]
    lo = [int(i) for i in lo if i < len(df) - 3]

    recent_hi = hi[-4:]
    recent_lo = lo[-4:]

    # Classify swing highs and lows.
    swing_highs = []
    for j, i in enumerate(recent_hi):
        value = float(highs[i])
        label = "SH"

        if j > 0:
            previous = float(highs[recent_hi[j - 1]])
            label = "HH" if value > previous else "LH"

        swing_highs.append({
            "type": label,
            "price": value,
            "time": df.index[i].isoformat(),
            "idx": i,
        })

    swing_lows = []
    for j, i in enumerate(recent_lo):
        value = float(lows[i])
        label = "SL"

        if j > 0:
            previous = float(lows[recent_lo[j - 1]])
            label = "HL" if value > previous else "LL"

        swing_lows.append({
            "type": label,
            "price": value,
            "time": df.index[i].isoformat(),
            "idx": i,
        })

    # Determine the underlying swing structure.
    structure_bias = "NEUTRAL"

    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        last_high = swing_highs[-1]["type"]
        last_low = swing_lows[-1]["type"]

        if last_high == "HH" and last_low == "HL":
            structure_bias = "BULLISH"

        elif last_high == "LH" and last_low == "LL":
            structure_bias = "BEARISH"

    # Detect breaks of the latest confirmed swing levels.
    last_swing_high = swing_highs[-1] if swing_highs else None
    last_swing_low = swing_lows[-1] if swing_lows else None

    bos = None
    choch = None

    if last_swing_high and price > last_swing_high["price"]:
        event = {
            "direction": "BULLISH",
            "level": last_swing_high["price"],
            "time": df.index[-1].isoformat(),
        }

        if structure_bias == "BEARISH":
            choch = event
        else:
            bos = event

    elif last_swing_low and price < last_swing_low["price"]:
        event = {
            "direction": "BEARISH",
            "level": last_swing_low["price"],
            "time": df.index[-1].isoformat(),
        }

        if structure_bias == "BULLISH":
            choch = event
        else:
            bos = event

    # Premium/discount based on the latest confirmed dealing range.
    dealing_range = None
    premium_discount = None
    midpoint = None

    if last_swing_high and last_swing_low:
        range_high = last_swing_high["price"]
        range_low = last_swing_low["price"]

        if range_high > range_low:
            midpoint = (range_high + range_low) / 2.0

            dealing_range = {
                "high": range_high,
                "low": range_low,
                "equilibrium": midpoint,
            }

            premium_discount = (
                "PREMIUM" if price > midpoint else "DISCOUNT"
            )

    # Build nearby support and resistance levels.
    levels = [
        dict(
            kind="resistance",
            price=float(highs[i]),
            t=df.index[i].isoformat(),
        )
        for i in hi[-3:] if highs[i] > price
    ] + [
        dict(
            kind="support",
            price=float(lows[i]),
            t=df.index[i].isoformat(),
        )
        for i in lo[-3:] if lows[i] < price
    ]

    for level in levels:
        level["zone"] = [
            level["price"] - 0.25 * a,
            level["price"] + 0.25 * a,
        ]

    reasons = [
        f"1h trend is {tr['label'].lower()} ({tr['structure']})",
        f"1h regime is {rg['label']}"
        + (
            f" (ADX {rg['adx']})"
            if rg["adx"] is not None else ""
        ),
        f"1h swing structure is {structure_bias.lower()}",
    ]

    if premium_discount:
        reasons.append(
            f"price is in {premium_discount.lower()} of the dealing range"
        )

    if bos:
        reasons.append(
            f"bullish/bearish BOS: {bos['direction'].lower()} "
            f"break of {bos['level']:.5f}"
        )

    if choch:
        reasons.append(
            f"CHoCH detected: {choch['direction'].lower()} "
            f"change of character"
        )

    # Determine directional bias.
    if rg["label"] == "volatile":
        bias = "NO TRADE"
        reasons.append("volatility is far above normal: stand aside")

    elif choch:
        bias = (
            "BUY" if choch["direction"] == "BULLISH" else "SELL"
        )
        reasons.append("CHoCH provides a potential directional shift")

    elif (
        structure_bias == "BULLISH"
        and tr["label"] == "Bullish"
        and premium_discount != "PREMIUM"
        and rg["label"] in ("trending", "transition")
    ):
        bias = "BUY"

    elif (
        structure_bias == "BEARISH"
        and tr["label"] == "Bearish"
        and premium_discount != "DISCOUNT"
        and rg["label"] in ("trending", "transition")
    ):
        bias = "SELL"

    else:
        bias = "NEUTRAL"
        reasons.append(
            "1h ICT structure is not sufficiently aligned for a directional bias"
        )

    return dict(
        bias=bias,
        trend=tr,
        regime=rg,
        levels=levels,
        atr=a,
        reasons=reasons,
        structure={
            "bias": structure_bias,
            "highs": swing_highs,
            "lows": swing_lows,
        },
        structure_bias=structure_bias,
        premium_discount=premium_discount,
        dealing_range=dealing_range,
        bos=bos,
        choch=choch,
    )


# ------------------------------------------------------------------
# 2. SETUPS (15m)
# ------------------------------------------------------------------

def setups(
    df: pd.DataFrame,
    symbol: str,
    bias: str,
    cfg: dict,
    enabled: list[str] | None = None,
    mode: str = "scalp"
):
    """Return fresh valid signals and rejected messages."""

    enabled = enabled or enabled_strategies(cfg)
    age = cfg["workflow"]["setup_max_age_bars"]

    d = df.iloc[-WINDOW:]
    last = len(d) - 1

    found, rejected = [], []

    for name in enabled:
        cls = STRATEGIES.get(name)

        if cls is None:
            rejected.append(f"{name}: strategy not registered")
            continue

        if mode not in cls.PRESETS:
            continue

        try:
            sigs = cls(mode).generate(d, symbol)

        except Exception as e:
            rejected.append(f"{name}: error {type(e).__name__}")
            continue

        for s in dedupe(sigs, cfg["risk"]["dedupe_bars"]):

            if s.idx < last - age + 1:
                continue

            why = invalidated(s, d)

            if why:
                rejected.append(
                    f"{cls.label} {s.direction}: {why}"
                )
                continue

            if bias == "NO TRADE":
                continue

            if (
                (bias == "BUY" and s.side == -1)
                or (bias == "SELL" and s.side == 1)
            ):
                rejected.append(
                    f"{cls.label} {s.direction}: against the 1h "
                    f"{bias.lower()} bias"
                )
                continue

            if bias == "NEUTRAL" and s.family not in NEUTRAL_OK:
                rejected.append(
                    f"{cls.label} {s.direction}: "
                    f"{FAMILIES.get(s.family, s.family)} "
                    "needs a clear 1h direction"
                )
                continue

            found.append(s)

    return found, rejected


# ------------------------------------------------------------------
# 3. EXECUTE (5m, optional 1m)
# ------------------------------------------------------------------

def execute(
    df5: pd.DataFrame,
    sig,
    a_setup: float,
    cfg: dict,
    df1: pd.DataFrame | None = None
) -> dict:
    """Confirm entries on 5m. ICT requires a retest and rejection."""

    wf, side = cfg["workflow"], sig.side

    if df5 is None or len(df5) < 3:
        return dict(
            ready=False,
            wait="not enough 5m candles",
            notes=[]
        )

    risk0 = (sig.entry - sig.sl) * side

    if risk0 <= 0:
        return dict(
            ready=False,
            wait="invalid setup risk",
            notes=[]
        )

    o, h, l, c = (
        df5[k].to_numpy(dtype=float)
        for k in ("open", "high", "low", "close")
    )

    a5 = float(atr(df5).iloc[-1])
    notes = []

    sig_time = pd.Timestamp(sig.time)
    after = np.asarray(df5.index > sig_time)

    px = float(c[-1])

    # Check whether the original limit entry was reached after the setup.
    touched_mask = (
        (l <= sig.entry) if side == 1 else (h >= sig.entry)
    ) & after

    if sig.entry_type == "limit":

        if not touched_mask.any():
            return dict(
                ready=False,
                wait=(
                    f"limit entry {sig.entry:.{_dec(sig.symbol)}f} "
                    "not reached yet"
                ),
                notes=notes
            )

        notes.append("price has reached the limit entry zone")
        entry = float(sig.entry)

    else:
        moved = (px - sig.entry) * side / risk0

        if moved > wf["chase_r"]:
            return dict(
                ready=False,
                wait=(
                    f"price already ran {moved:.1f}R from the setup "
                    "entry: wait for a pullback"
                ),
                notes=notes
            )

        entry = px

    # ICT-specific confirmation.
    if sig.strategy == "ict":

        if sig.entry_type != "limit":
            return dict(
                ready=False,
                wait=(
                    "ICT setup requires a limit retest of its "
                    "OB/FVG overlap entry"
                ),
                notes=notes
            )

        touch_indices = np.flatnonzero(touched_mask)
        last_touch = int(touch_indices[-1])

        # Require a rejection candle AFTER the last touch.
        if last_touch >= len(df5) - 1:
            return dict(
                ready=False,
                wait=(
                    "price touched the ICT entry zone; waiting "
                    "for the next 5m rejection candle"
                ),
                notes=notes
            )

        if side == 1:
            ok = (
                c[-1] > o[-1]
                and c[-1] > sig.entry
                and c[-1] > h[-2]
            )
            description = "bullish 5m rejection"

        else:
            ok = (
                c[-1] < o[-1]
                and c[-1] < sig.entry
                and c[-1] < l[-2]
            )
            description = "bearish 5m rejection"

        if not ok:
            return dict(
                ready=False,
                wait=(
                    "ICT entry zone touched; waiting for a 5m "
                    "rejection candle in the trade direction"
                ),
                notes=notes
            )

        notes.append(
            description + " confirmed after the retest"
        )

    # Existing confirmation for non-ICT strategies.
    else:

        ok = (
            c[-1] > o[-1] and c[-1] > h[-2]
            if side == 1
            else c[-1] < o[-1] and c[-1] < l[-2]
        )

        if not ok:
            return dict(
                ready=False,
                wait=(
                    "waiting for a 5m candle that closes in the "
                    "trade direction through the previous high/low"
                ),
                notes=notes
            )

        notes.append(
            "5m candle confirmed: closed "
            + (
                "up through the previous high"
                if side == 1
                else "down through the previous low"
            )
        )

    # Optional 1m precision.
    if wf.get("use_precision"):

        if df1 is None or len(df1) < 30:
            notes.append(
                "1m precision requested but 1m data is missing, skipped"
            )

        else:
            o1, h1, l1, c1 = (
                df1[k].to_numpy(dtype=float)
                for k in ("open", "high", "low", "close")
            )

            ok1 = (
                c1[-1] > o1[-1] and c1[-1] > h1[-2]
                if side == 1
                else c1[-1] < o1[-1] and c1[-1] < l1[-2]
            )

            if not ok1:
                return dict(
                    ready=False,
                    wait=(
                        "setup is valid, waiting for the "
                        "1m confirmation candle"
                    ),
                    notes=notes
                )

            if sig.entry_type == "market":
                entry = float(c1[-1])

            notes.append(
                "1m confirmation candle agrees (precision entry)"
            )

    # Stop refinement from 5m structure.
    sl = float(sig.sl)
    seg = df5.iloc[-30:]

    piv = pivot_idx(
        seg["low"].to_numpy()
        if side == 1
        else seg["high"].to_numpy(),
        2,
        "min" if side == 1 else "max"
    )

    if piv:
        j = piv[-1]

        cand = (
            float(seg["low"].iloc[j] - 0.2 * a5)
            if side == 1
            else float(seg["high"].iloc[j] + 0.2 * a5)
        )

        tighter = (
            cand > sl if side == 1 else cand < sl
        )

        if tighter and (entry - cand) * side >= a5:
            notes.append(
                f"stop refined to the last 5m swing "
                f"({cand:.{_dec(sig.symbol)}f}) instead of "
                f"{sl:.{_dec(sig.symbol)}f}"
            )
            sl = cand

    if (entry - sl) * side <= 0:
        return dict(
            ready=False,
            wait="stop would be on the wrong side after refinement",
            notes=notes
        )

    return dict(
        ready=True,
        entry=entry,
        sl=sl,
        notes=notes,
        wait=None
    )


# ------------------------------------------------------------------
# 4. EVALUATE EVERYTHING
# ------------------------------------------------------------------

def evaluate(
    symbol: str,
    frames: dict,
    cfg: dict | None = None,
    events: list | None = None,
    now: pd.Timestamp | None = None,
    enabled: list[str] | None = None
) -> dict:
    """Return BUY / SELL / WAIT / NO TRADE and all workflow stages."""

    cfg = cfg or load_config()
    wf = cfg["workflow"]
    now = now or pd.Timestamp.now(tz="UTC")

    dec = _dec(symbol)

    tf = dict(
        plan=wf["plan"],
        setup=wf["setup"],
        execute=wf["execute"],
        precision=wf["precision"]
    )

    out = dict(
        symbol=symbol,
        state="NO TRADE",
        timeframes=tf,
        stages={},
        reasons=[],
        rejected=[],
        signal=None,
        bias=None
    )

    stages = out["stages"]

    def finish(state, reason=None):
        out["state"] = state

        if reason:
            out["reasons"].append(reason)

        return out

    df_p, df_s, df_e, df_m = (
        frames.get(tf[k])
        for k in ("plan", "setup", "execute", "precision")
    )

    missing = [
        tf[k]
        for k, d in (
            ("plan", df_p),
            ("setup", df_s),
            ("execute", df_e)
        )
        if d is None or len(d) < MIN_BARS[k]
    ]

    if missing:
        stages["plan"] = dict(
            status="fail",
            text=f"missing or too short: {', '.join(missing)}"
        )

        return finish(
            "NO TRADE",
            f"not enough data on {', '.join(missing)}"
        )

    warn = (
        upcoming_high(events or [], symbol, now)
        if events else None
    )

    if warn:
        stages["news"] = dict(
            status="fail",
            text=warn
        )

    # 1. Higher-timeframe plan.
    pl = plan(df_p, symbol)
    out["bias"] = pl["bias"]

    out["plan"] = dict(
        bias=pl["bias"],
        trend=pl["trend"],
        regime=pl["regime"],
        reasons=pl["reasons"],
        levels=pl["levels"][:6]
    )

    stages["plan"] = dict(
        status=(
            "pass"
            if pl["bias"] in ("BUY", "SELL")
            else "wait"
            if pl["bias"] == "NEUTRAL"
            else "fail"
        ),
        text=(
            f"{tf['plan']} bias {pl['bias']}: "
            + "; ".join(pl["reasons"])
        )
    )

    if warn:
        return finish("NO TRADE", warn)

    if pl["bias"] == "NO TRADE":
        return finish("NO TRADE", "; ".join(pl["reasons"]))

    # 2. Fifteen-minute setup.
    found, rejected = setups(
        df_s,
        symbol,
        pl["bias"],
        cfg,
        enabled
    )

    out["rejected"] = rejected

    reg15 = current_regime(df_s)
    sess = str(session_labels(df_s.index)[-1])

    in_kz = sess in (
        "London KZ",
        "NY AM KZ",
        "NY PM KZ"
    )

    best = combine(
        found,
        reg15["label"],
        pl["bias"] if pl["bias"] in ("BUY", "SELL") else "",
        in_kz
    )

    if not best["side"]:
        stages["setup"] = dict(
            status="wait",
            text=f"no valid {tf['setup']} setup right now"
        )

        return finish(
            "WAIT",
            "no valid setup on " + tf["setup"] + " yet"
        )

    sig = max(
        best["signals"],
        key=lambda s: s.rr
    )

    stages["setup"] = dict(
        status="pass",
        text=(
            f"{tf['setup']} setup: "
            + ", ".join(
                sorted({
                    STRATEGIES[s.strategy].label
                    for s in best["signals"]
                })
            )
        )
    )

    # 3. Five-minute entry trigger.
    a15 = float(atr(df_s).iloc[-1])

    ex = execute(
        df_e,
        sig,
        a15,
        cfg,
        df_m
    )

    if not ex["ready"]:
        stages["trigger"] = dict(
            status="wait",
            text=ex["wait"]
        )

        out["setup"] = dict(
            strategy=sig.strategy,
            direction=sig.direction,
            entry=sig.entry,
            sl=sig.sl,
            tp=sig.tp
        )

        return finish("WAIT", ex["wait"])

    stages["trigger"] = dict(
        status="pass",
        text="; ".join(ex["notes"]) or "confirmed"
    )

    # 4. Risk validation.
    entry, sl = ex["entry"], ex["sl"]
    risk = (entry - sl) * sig.side

    rr_final = (
        (sig.tp - entry) * sig.side / risk
        if risk > 0 else 0
    )

    ok, why = validate(
        dict(
            side=sig.side,
            entry=entry,
            sl=sl,
            tp=sig.tp
        ),
        a15,
        symbol,
        cfg,
        sess,
        reg15["vol_ratio"],
        sig.family
    )

    if not ok:
        stages["risk"] = dict(
            status="fail",
            text="; ".join(why)
        )

        out["rejected"] = out["rejected"] + [
            f"{sig.direction} "
            f"{STRATEGIES[sig.strategy].label}: {w}"
            for w in why
        ]

        return finish(
            "NO TRADE",
            "risk check failed: " + "; ".join(why)
        )

    stages["risk"] = dict(
        status="pass",
        text=(
            f"risk {risk / pip_size(symbol):.1f} pips, "
            f"RR {rr_final:.2f}"
        )
    )

    # 5. Final signal.
    size = position_size(
        cfg["risk"]["account"],
        cfg["risk"]["risk_pct"],
        entry,
        sl,
        symbol
    )

    cls = STRATEGIES[sig.strategy]

    expl = [
        sig.reason,
        (
            f"{tf['plan']} bias is {pl['bias']} "
            f"({pl['trend']['label'].lower()}, "
            f"{pl['regime']['label']})"
        ),
        *best["notes"],
        *ex["notes"]
    ]

    expl += [
        f"also supported by {STRATEGIES[s.strategy].label}"
        for s in best["signals"]
        if s is not sig
    ][:3]

    if best["opposing"]:
        expl.append(
            "note: "
            + ", ".join(best["opposing"])
            + " ideas point the other way"
        )

    signal = dict(
        instrument=symbol,
        direction=sig.direction,
        strategy=cls.label,
        strategy_key=sig.strategy,
        family=sig.family,
        timeframe=(
            f"{tf['setup']} setup, "
            f"{tf['execute']} entry "
            f"(plan {tf['plan']})"
        ),
        entry=round(entry, dec),
        entry_zone=[
            round(min(entry, sig.entry), dec),
            round(max(entry, sig.entry), dec)
        ],
        stop_loss=round(sl, dec),
        take_profit=[
            round(float(entry + sig.side * risk), dec),
            round(float(sig.tp), dec)
        ],
        risk_reward=round(rr_final, 2),
        risk_pips=round(risk / pip_size(symbol), 1),
        confidence=best["score"],
        confidence_note=(
            "confluence score (how much independent evidence "
            "lines up), not a win probability"
        ),
        regime=reg15["label"],
        timestamp=pd.Timestamp(df_e.index[-1]).isoformat(),
        invalidation=sig.invalidation,
        entry_type=sig.entry_type,
        expiry=int(getattr(sig, "expiry", 0) or 0),
        dec=dec,
        exec_min=BAR_MIN_WF.get(tf["execute"], 5),
        setup_min=BAR_MIN_WF.get(tf["setup"], 15),
        explanation=expl,
        position=size,
        rejection_reasons=out["rejected"][:5]
    )

    out["signal"] = signal

    out["setup"] = dict(
        strategy=sig.strategy,
        direction=sig.direction,
        entry=sig.entry,
        sl=sig.sl,
        tp=sig.tp
    )

    return finish(sig.direction)
