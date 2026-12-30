"""As-of scoring adapter. Inputs are completed quotes, never precomputed signals."""

import pandas as pd
import numpy as np
from .features import build_state, force, break_sql, QUERIES
from .source import db
from .fit import score, fields, KEY
from .account import gates, plans
from .rules import select, from_snapshot


def normalize(rows, day):
    q = pd.DataFrame(rows)
    if q.ts_code.duplicated().any() or not q.quote_time.str.startswith(day).all():
        raise ValueError("duplicate or stale quote")
    return pd.DataFrame(
        dict(
            ts_code=q.ts_code,
            dt=day,
            open=q.open,
            close=q.price,
            low=q.low,
            high=q.high,
            pre_close=q.prev_close,
            units=q.volume * 100,
            amount=q.amount_yuan,
            up_limit=q.limit_up,
            down_limit=q.limit_down,
            float_mv=(q.float_mv * 1e8).round(3),
            turnover_ratio=q.turnover,
            is_st=q.name.str.contains("ST|退", case=False),
        )
    )


def minute_bars(ticks, day, clock):
    """Convert tick-like observations into bars. No extrapolation of absent extrema."""
    x = pd.DataFrame(ticks)
    if not x.quote_time.str.startswith(day).all():
        raise ValueError("wrong session")
    t = pd.to_datetime(x.quote_time, format="%Y%m%d%H%M%S")
    x["minute_no"] = (t.dt.hour - 9) * 60 + t.dt.minute + t.dt.second.gt(0).astype(int)
    if not x.minute_no.between(31, clock).all():
        raise ValueError("future snapshot")
    x = x.sort_values(["ts_code", "quote_time"], kind="stable")
    g = x.groupby(["ts_code", "minute_no"], sort=False)
    m = g.agg(
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        amount=("amount_yuan", "last"),
        vol=("volume", "last"),
    ).reset_index()
    for k in ["amount", "vol"]:
        m[k] = m.groupby("ts_code")[k].diff().fillna(m[k])
    if (m[["vol", "amount"]] < 0).any().any():
        raise ValueError("nonmonotone counters")
    m["vol"] *= 100
    m["dt"] = day
    return m, x.drop_duplicates("ts_code", keep="last")


def infer(out, day, previous, ticks, index_quote, sector_map, pool=None, clock=60):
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
        z["p_" + k] = score(folder, month, k, z) if len(z) else np.nan
        z["ref_" + k] = refs[(refs.period == month) & (refs["head"] == k)].ref.item()
    for k in ("fill", "profit", "loss"):
        b["p_" + k] = (
            score(out / "breakout", pd.Period(day, freq="Q"), k, b)
            if len(b)
            else np.nan
        )
    morning = select(from_snapshot(m), "surge")
    return (
        first,
        morning,
        b,
        ex,
        plans(first, morning, b, flags),
        plans(first, morning, b, flags, original=True),
    )


def attach_live(a, pool, folder, prev):
    from .fit import attach

    first, ex = attach(a, pool)
    # Prior close context is state computed at end of the previous trading day.
    state = pd.read_parquet(
        folder / "mood.parquet", filters=[("dt", "=", prev)]
    ).rename(columns={"dt": "prev"})
    if len(state) != 1:
        raise ValueError("missing previous state")
    return first, ex.merge(state, on="prev", validate="m:1")
