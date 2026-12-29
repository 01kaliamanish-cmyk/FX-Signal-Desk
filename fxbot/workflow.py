
def execute(df5: pd.DataFrame, sig, a_setup: float, cfg: dict, df1: pd.DataFrame | None = None) -> dict:
    """Entry confirmation on 5m; ICT requires an OB/FVG entry retest and rejection."""
    wf, side = cfg["workflow"], sig.side

    risk0 = (sig.entry - sig.sl) * side
    if risk0 <= 0:
        return dict(ready=False, wait="invalid setup risk", notes=[])

    if df5 is None or len(df5) < 2:
        return dict(ready=False, wait="not enough 5m candles for confirmation", notes=[])

    o, h, l, c = (
        df5[k].to_numpy(dtype=float)
        for k in ("open", "high", "low", "close")
    )

    a5 = float(atr(df5).iloc[-1])
    if not np.isfinite(a5) or a5 <= 0:
        return dict(ready=False, wait="5m ATR is not available yet", notes=[])

    notes = []
    sig_time = pd.Timestamp(sig.time)
    after = df5.index > sig_time
    px = float(c[-1])

    if sig.entry_type == "limit":
        touched = (
            bool(
                (
                    (l[after] <= sig.entry)
                    if side == 1
                    else (h[after] >= sig.entry)
                ).any()
            )
            if after.any()
            else False
        )

        if not touched:
            return dict(
                ready=False,
                wait=f"limit entry {sig.entry:.{_dec(sig.symbol)}f} not reached yet",
                notes=notes,
            )

        notes.append("price has reached the limit entry zone")
        entry = float(sig.entry)

    else:
        moved = (px - sig.entry) * side / risk0
        if moved > wf["chase_r"]:
            return dict(
                ready=False,
                wait=f"price already ran {moved:.1f}R from the setup entry: wait for a pullback",
                notes=notes,
            )
        entry = px

    # ICT-specific confirmation:
    # price must revisit the OB/FVG overlap entry and reject it on the latest
    # closed 5m candle. A candle from before the setup cannot confirm it.
    if sig.strategy == "ict":
        if not after[-1]:
            return dict(
                ready=False,
                wait="waiting for a new 5m candle after the ICT setup",
                notes=notes,
            )

        tolerance = 0.10 * a5

        if side == 1:
            retest = l[-1] <= entry + tolerance
            rejection = c[-1] > entry and c[-1] > o[-1]
        else:
            retest = h[-1] >= entry - tolerance
            rejection = c[-1] < entry and c[-1] < o[-1]

        if not retest:
            return dict(
                ready=False,
                wait="ICT setup valid: waiting for price to retest the OB/FVG overlap entry",
                notes=notes,
            )

        if not rejection:
            return dict(
                ready=False,
                wait="ICT entry retested: waiting for a 5m rejection candle in the trade direction",
                notes=notes,
            )

        notes.append(
            "ICT 5m confirmation: OB/FVG overlap entry retested and rejected in the trade direction"
        )

    else:
        # Existing confirmation for all non-ICT strategies.
        ok = (
            c[-1] > o[-1] and c[-1] > h[-2]
            if side == 1
            else c[-1] < o[-1] and c[-1] < l[-2]
        )

        if not ok:
            return dict(
                ready=False,
                wait="waiting for a 5m candle that closes in the trade direction through the previous high/low",
                notes=notes,
            )

        notes.append(
            "5m candle confirmed: closed "
            + (
                "up through the previous high"
                if side == 1
                else "down through the previous low"
            )
        )

    # Optional 1m precision: refines an existing setup, never creates a trade.
    if wf.get("use_precision"):
        if df1 is None or len(df1) < 30:
            notes.append("1m precision requested but 1m data is missing, skipped")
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
                    wait="setup is valid, waiting for the 1m confirmation candle",
                    notes=notes,
                )

            entry = float(c1[-1]) if sig.entry_type == "market" else entry
            notes.append("1m confirmation candle agrees (precision entry)")

    # Stop refinement from 5m structure:
    # only tighten the setup stop, never widen it.
    sl = float(sig.sl)
    seg = df5.iloc[-30:]

    piv = pivot_idx(
        seg["low"].to_numpy() if side == 1 else seg["high"].to_numpy(),
        2,
        "min" if side == 1 else "max",
    )

    if piv:
        j = piv[-1]
        cand = (
            float(seg["low"].iloc[j] - 0.2 * a5)
            if side == 1
            else float(seg["high"].iloc[j] + 0.2 * a5)
        )

        tighter = cand > sl if side == 1 else cand < sl

        if (
            tighter
            and (entry - cand) * side >= 1.0 * a5
            and (entry - cand) * side > 0
        ):
            notes.append(
                f"stop refined to the last 5m swing ({cand:.{_dec(sig.symbol)}f}) "
                f"instead of {sl:.{_dec(sig.symbol)}f}"
            )
            sl = cand

    if (entry - sl) * side <= 0:
        return dict(
            ready=False,
            wait="stop would be on the wrong side after refinement",
            notes=notes,
        )

    return dict(ready=True, entry=entry, sl=sl, notes=notes, wait=None)
