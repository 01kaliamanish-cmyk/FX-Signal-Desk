
def execute(df5: pd.DataFrame, sig, a_setup: float, cfg: dict, df1: pd.DataFrame | None = None) -> dict:
    """5m entry confirmation. ICT signals require an OB/FVG retest and rejection."""
    wf, side = cfg["workflow"], sig.side
    risk0 = (sig.entry - sig.sl) * side

    if risk0 <= 0 or len(df5) < 3:
        return dict(ready=False, wait="not enough valid 5m data or invalid setup risk", notes=[])

    o, h, l, c = (
        df5[k].to_numpy(dtype=float)
        for k in ("open", "high", "low", "close")
    )
    a5 = float(atr(df5).iloc[-1])
    notes = []
    sig_time = pd.Timestamp(sig.time)
    after = df5.index > sig_time
    px = float(c[-1])

    if sig.entry_type == "limit":
        touched_mask = (
            (l <= sig.entry) if side == 1 else (h >= sig.entry)
        ) & after

        if not touched_mask.any():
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

    # ICT-specific 5m retest and rejection confirmation.
    if sig.strategy == "ict":
        touch_indices = np.flatnonzero(touched_mask) if sig.entry_type == "limit" else np.array([], dtype=int)

        if sig.entry_type != "limit":
            return dict(
                ready=False,
                wait="ICT setup requires a limit retest of its OB/FVG overlap zone",
                notes=notes,
            )

        last_touch = int(touch_indices[-1])

        if last_touch >= len(df5) - 1:
            return dict(
                ready=False,
                wait="price has touched the ICT entry zone; waiting for the next 5m rejection candle",
                notes=notes,
            )

        if side == 1:
            ok = (
                c[-1] > o[-1]
                and c[-1] > sig.entry
                and c[-1] > h[-2]
            )
            description = "bullish 5m rejection from the ICT entry zone"
        else:
            ok = (
                c[-1] < o[-1]
                and c[-1] < sig.entry
                and c[-1] < l[-2]
            )
            description = "bearish 5m rejection from the ICT entry zone"

        if not ok:
            return dict(
                ready=False,
                wait="ICT entry zone touched; waiting for a 5m rejection candle in the trade direction",
                notes=notes,
            )

        notes.append(description + " confirmed after the retest")

    else:
        # Existing generic confirmation for non-ICT strategies.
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
            + ("up through the previous high" if side == 1 else "down through the previous low")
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

    # Stop refinement from 5m structure.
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

        if tighter and (entry - cand) * side >= a5:
            notes.append(
                f"stop refined to the last 5m swing ({cand:.{_dec(sig.symbol)}f}) instead of {sl:.{_dec(sig.symbol)}f}"
            )
            sl = cand

    if (entry - sl) * side <= 0:
        return dict(
            ready=False,
            wait="stop would be on the wrong side after refinement",
            notes=notes,
        )

    return dict(ready=True, entry=entry, sl=sl, notes=notes, wait=None)
