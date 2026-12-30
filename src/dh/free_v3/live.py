"""Single-session signals from completed quotes and prior, versioned state."""

from .replay import locked
import pandas as pd
from dh.free_hold.live import normalize, score, select
from dh.free_v2.live import panel, snapshot, asof
from dh.free_v2.confirm import enrich, score_rank, FACTORS
from .policy import CONTROL, decide
from .model import KEY, KNOWN, read, context, features, inputs


def infer(
    root,
    stage,
    day,
    previous,
    ticks,
    index_quote,
    maps,
    indices,
    deals,
    sales,
    chips,
    clock,
):
    configs = locked(stage)
    cal = read("cal", day, root=root)
    prev = cal.set_index("dt").at[day, "prev"]
    vintage, members = snapshot(maps, prev)
    sectors = members.set_index("ts_code").sector.to_dict()
    a, m, b, flags, ex, bars = panel(
        root, day, previous, ticks, index_quote, sectors, clock=clock, feb=True
    )
    dates = cal[cal.dt <= prev].tail(60)
    indices = indices[indices.dt.isin(dates.dt)]
    if (
        len(dates) != 60
        or indices.duplicated(["dt", "market"]).any()
        or any(
            set(dates.dt) - set(indices.loc[indices.market == k, "dt"])
            for k in ("SH", "SZ")
        )
    ):
        raise ValueError("index coverage")
    events = asof(
        dates, read("history", prev, dates.dt.min(), root=root), indices, deals, sales
    )
    chips = chips[chips.dt == prev]
    if chips.empty:
        raise ValueError("missing prior chips")
    w = (
        pd.read_csv(root / "ridge.csv")
        .set_index("q")
        .loc[str(pd.Period(day, freq="Q"))]
    )
    if not str(w["last"]) < str(w.cut) <= day:
        raise ValueError("future weights")
    x, ranks = enrich(m, chips, bars)
    ranked = score_rank(x, ranks, w[FACTORS].to_numpy(float))
    best = select(ranked.assign(leader=ranked.total), "surge")
    yesterday = normalize(previous, prev)
    yesterday["sector"] = yesterday.ts_code.map(sectors)
    raw = pd.concat(
        [read("raw", cal.dt.iloc[-3], cal.dt.iloc[-70], root=root), yesterday],
        ignore_index=True,
    )
    snap = (
        bars[bars.minute_no <= 35]
        .sort_values("minute_no")
        .groupby(KEY, as_index=False)
        .agg(
            n35=("minute_no", "size"),
            px35=("close", "last"),
            hi35=("high", "max"),
            vol35=("vol", "sum"),
            cash35=("amount", "sum"),
        )
    )
    quotes = pd.DataFrame(ticks).drop_duplicates("ts_code")
    snap["pre_close"] = snap.ts_code.map(quotes.set_index("ts_code").prev_close)
    ctx = context(raw, cal, snap)
    dest = stage / "validation"
    refs = pd.read_csv(dest / "folds.csv", dtype=str)
    heads = {"original": a, "off": a.iloc[:0]}
    orders = {}
    for name, cfg in dict(configs, Only23=CONTROL).items():
        mode = cfg[0]
        if mode not in heads:
            z = inputs(features(a, ctx, chips), mode)
            month = day[:6]
            for k in KNOWN:
                row = refs[
                    (refs["mode"] == mode)
                    & (refs["head"] == k)
                    & (refs.cut == month + "01")
                ]
                if row["last"].item() >= month + "01":
                    raise ValueError("future model")
                z["p_" + k] = (
                    score(dest / mode, month, k, z) if len(z) else float("nan")
                )
                z["ref_" + k] = float(row.ref.item())
            heads[mode] = z
        orders[name] = decide(cfg, heads[mode], best, b, flags, events, cal, ctx)
    mood = read("qq/mood", prev, prev, root=root).iloc[0]
    return (
        heads,
        ranked,
        b,
        ex,
        orders,
        dict(
            map_date=vintage,
            risk=bool(mood.risk),
            breadth=mood.breadth,
            groups=flags.loc[day, "groups"],
        ),
    )
