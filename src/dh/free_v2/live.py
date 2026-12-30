from .portfolio import canonical
from dh.free_hold.live import (
    normalize,
    minute_bars,
    attach_live,
    build_state,
    force,
    break_sql,
    QUERIES,
    db,
    score,
    fields,
    gates,
    plans,
    select,
)
import pandas as pd, numpy as np


def panel(
    out, day, previous, ticks, index_quote, sector_map, pool=None, clock=60, feb=False
):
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
            score(out / ("feb" if feb else "breakout"), pd.Period(day, freq="Q"), k, b)
            if len(b)
            else np.nan
        )
    return first, m, b, flags, ex, bars


from .portfolio import veto
from .risk import asof
from .sector import snapshot


def infer(
    out,
    day,
    previous,
    ticks,
    index_quote,
    maps,
    indices,
    deals,
    sales,
    clock=60,
    chips=None,
    split=False,
    feb=False,
):
    """Consume a verified map and as-of event windows. Return orders before cash/risk checks."""
    cal = pd.read_parquet(out / "cal.parquet")
    prev = cal.set_index("dt").loc[day, "prev"]
    vintage, members = snapshot(maps, prev)
    sectors = members.set_index("ts_code").sector.to_dict()
    a, m, b, f, ex, bars = panel(
        out, day, previous, ticks, index_quote, sectors, clock=clock, feb=feb
    )
    dates = cal[cal.dt <= prev].tail(60)
    h = pd.read_parquet(
        out / "history.parquet",
        filters=[("dt", ">=", dates.dt.min()), ("dt", "<=", prev)],
    )
    indices = indices[indices.dt.isin(dates.dt)]
    if indices.duplicated(["dt", "market"]).any() or any(
        set(dates.dt) - set(indices.loc[indices.market == k, "dt"])
        for k in ["SH", "SZ"]
    ):
        raise ValueError("index coverage")
    events = asof(dates, h, indices, deals, sales)
    state = pd.read_parquet(out / "qq/mood.parquet", filters=[("dt", "=", prev)]).iloc[
        0
    ]
    if chips is None:
        ranked = canonical(m)
        best = select(ranked, "surge")
    else:
        from .confirm import enrich, score_rank, FACTORS

        q = str(pd.Period(day, freq="Q"))
        weights = pd.read_csv(out / "ridge.csv").set_index("q").loc[q]
        if str(weights["last"]) >= day:
            raise ValueError("invalid training horizon")
        x, ranks = enrich(m, chips[chips.dt == prev], bars)
        ranked = score_rank(x, ranks, weights[FACTORS].to_numpy(float))
        best = select(ranked.assign(leader=ranked.total), "surge")
    plan = plans(a, best, b, f, industry=True, original=split)
    picked = veto(plan, events, cal)
    return (
        a,
        ranked,
        b,
        ex,
        picked,
        dict(
            map_date=vintage,
            risk=bool(state.risk),
            breadth=state.breadth,
            groups=f.loc[day, "groups"],
        ),
    )
