"""Rebuild the unranked three legs from completed bars using the frozen adapter."""

import pandas as pd
import numpy as np
from dh.free_hold.live import (
    normalize,
    minute_bars,
    build_state,
    force,
    break_sql,
    QUERIES,
    db,
    fields,
    score,
    gates,
    attach_live,
)
from .model import choose, score_rank, enrich, FACTORS
from .events import asof
from .train import infer_first


def panel(out, day, previous, ticks, index_quote, sector_map, pool=None, clock=60):
    if clock not in (35, 60):
        raise ValueError(clock)
    cal = pd.read_parquet(out / "cal.parquet")
    prev = cal.set_index("dt").loc[day, "prev"]
    if index_quote["ts_code"] != "000001.SH" or not index_quote[
        "quote_time"
    ].startswith(prev):
        raise ValueError("stale index")
    if (
        index_quote["quote_time"][8:14] < "150000"
        or not (pd.DataFrame(previous).quote_time.str[8:14] >= "150000").all()
    ):
        raise ValueError("incomplete prior close")
    idx = pd.read_parquet(out / "index.parquet", filters=[("dt", "<", prev)])
    idx.loc[len(idx)] = [prev, index_quote["price"]]
    yesterday = normalize(previous, prev)
    yesterday["sector"] = yesterday.ts_code.map(sector_map)
    bars, latest = minute_bars(ticks, day, clock)
    complete = bars.groupby("ts_code").minute_no.nunique().eq(clock - 30).sum()
    if complete < len(yesterday) * 0.95:
        raise ValueError("incomplete intraday coverage")
    today = normalize(latest, day)
    today["sector"] = today.ts_code.map(sector_map)
    today[["close", "low", "high", "units", "amount", "float_mv", "turnover_ratio"]] = (
        np.nan
    )
    if pool is not None and (pool.empty or not pool.trade_date.eq(prev).all()):
        raise ValueError("missing pool")
    with db() as c:
        c.register("bars", bars)
        c.register("cal", cal)
        c.register("quotes", pd.concat([yesterday, today], ignore_index=True))
        for k in ("raw", "snap"):
            c.read_parquet(str(out / (k + ".parquet"))).create_view("past_" + k)
        c.execute(
            "create temp table raw as select * from past_raw where dt<? union all by name select * from quotes",
            [prev],
        )
        start = cal[cal.dt < day].dt.iloc[-30]
        cols = ",".join(
            f"{fn} filter(minute_no<={t}) {k}{t}"
            for t in (35, 45, 60)
            for k, fn in dict(
                px=f"max(case when minute_no={t} then close end)",
                vol="sum(vol)",
                cash="sum(amount)",
                hi="max(high)",
                lo="min(low)",
                n="count(*)",
            ).items()
        )
        c.execute(
            f"""create temp table snap as select * from past_snap where dt>=? and dt<? union all by name
  select ts_code,dt,{cols} from bars group by 1,2""",
            [start, day],
        )
        build_state(c)
        h = c.execute(
            "select * from (" + QUERIES["history"] + ") where dt=?", [prev]
        ).df()
        a = c.execute(
            "select * from observations where dt=? and sealed and not prior_st and not is_st order by ts_code",
            [day],
        ).df()
        m = c.execute(QUERIES["morning"] + " and dt=? order by ts_code", [day]).df()
        force(c)
        c.execute(
            "insert into force select ts_code,dt,60,0,0,0 from observations where dt<?",
            [day],
        )
        b = c.execute("select * from (" + break_sql(60) + ") where dt=?", [day]).df()
    flags = gates(h, idx, cal)
    folder = out / ("qq" if pool is None else "em")
    first, ex = attach_live(a, pool, folder, prev)
    month = day[:6]
    refs = pd.read_csv(folder / "folds.csv", dtype={"period": str})
    for k in fields(pool is not None):
        z = ex if k == "exit" else first
        if k == "exit":
            z["p_exit"] = score(folder, month, k, z) if len(z) else np.nan
        z["ref_" + k] = refs[(refs.period == month) & (refs["head"] == k)].ref.item()
    for k in ("fill", "profit", "loss"):
        b["p_" + k] = (
            score(out / "breakout", pd.Period(day, freq="Q"), k, b)
            if len(b)
            else np.nan
        )
    return first, m, b, flags, ex


def infer(
    root,
    day,
    previous,
    ticks,
    index_quote,
    sector_map,
    chips,
    history,
    indices,
    board,
    seats,
    deals,
    sales,
    clock=60,
):
    base = root / "base"
    cal = pd.read_parquet(base / "cal.parquet")
    past = cal[cal.dt < day].tail(60)
    prev = past.dt.iloc[-1]
    if not all(
        prev in set(t)
        for t in [history.dt, chips.dt, board.trade_date, seats.trade_date]
    ):
        raise ValueError("incomplete close state")
    if set(indices[indices.dt == prev].market) != {"SH", "SZ"}:
        raise ValueError("missing indices")
    if (chips.dt > prev).any() or (history.dt > prev).any():
        raise ValueError("future state")
    events = asof(past, history, indices, board, seats, deals, sales)
    events = events[events.prev == prev]
    a, m, b, flags, ex = panel(
        base, day, previous, ticks, index_quote, sector_map, clock=clock
    )
    a = infer_first(root, a, chips, day)
    m, r = enrich(m, chips, events)
    w = (
        pd.read_csv(root / "ridge.csv", float_precision="round_trip")
        .set_index("q")
        .loc[str(pd.Period(day, freq="Q"))]
    )
    if str(w["last"]) >= str(w["cut"]) or str(w["cut"]) >= day:
        raise ValueError("unsafe fold")
    m = score_rank(m, r, w[FACTORS].astype(float))
    picks = [choose(a, m, b, flags, events, 4, scope) for scope in (False, True)]
    return a, m, b, ex, *picks
