"""Historical proxy experiment. No online model publication."""

import sys
from pathlib import Path
import pandas as pd
from dh.live.window_model import fit, features, score, select
from dh.pulse.backtest import events
from window_study import simulate

CUTS = [f"2026{m:02}01" for m in range(1, 13)] + ["20270101"]
AM = (935, 940, 955, 1000, 1005)
PM = (1430, 1445, 1450)


def labels(x, days):
    g = x.groupby("ts_code")
    overnight = (
        x.close / x.price * g.p935.shift(-1) / g.prev_close.shift(-1) - 1
    ).clip(-0.2, 0.2)
    sealed = (x.close - x.limit_up).abs().lt(0.005)
    triple = (
        sealed
        & sealed.groupby(x.ts_code).shift(-1).eq(True)
        & sealed.groupby(x.ts_code).shift(-2).eq(True)
    )
    known = g.trade_date.shift(-2)
    valid = (
        known.eq(x.trade_date.map(dict(zip(days, days[2:]))))
        & overnight.notna()
        & g.prev_close.shift(-1).gt(0)
    )
    return pd.DataFrame(
        dict(net=overnight, seal=sealed, loss=overnight.lt(-0.03), triple=triple)
    ), known.where(valid)


def executable_targets(bars, x, y, idx, t):
    """Use the first affordable 100-share fill for training only; rejection earns zero."""
    import numpy as np

    a = bars.loc[idx]
    cap = np.minimum((a.limit_up * 100).round() - 1, (a[f"p{t}"] * 101).round())
    entry = pd.Series(np.nan, index=idx)
    valid = (a.limit_up > a.down_limit) & (a.down_limit > 0)
    for j in (t + 2, t + 3):
        vol = a[f"vol{j}"]
        mid = a[f"amount{j}"] / vol
        lo, hi = a[f"low{j}"], a[f"high{j}"]
        possible = (
            valid
            & entry.isna()
            & vol.ge(20000)
            & lo.gt(0)
            & hi.gt(0)
            & mid.gt(0)
            & mid.between(lo - 0.005, hi + 0.005)
            & (hi * 100).round().le(cap)
        )
        px = np.minimum(cap, np.ceil(mid * 100.1 - 1e-8)) / 100
        entry.loc[possible] = px.loc[possible]
    # Same 15% initial budget for the label on every date, independent of realized NAV.
    entry = entry.where(a[f"p{t}"] * 101 <= 7500)
    net = (
        ((1 + y.loc[idx, "net"]) * x.loc[idx, "price"] / entry - 1)
        .clip(-0.20, 0.20)
        .fillna(0)
    )
    y.loc[idx, "net"] = net
    y.loc[idx, "loss"] = net.lt(-0.03)
    for field in ("seal", "triple"):
        y.loc[idx, field] = y.loc[idx, field] & entry.notna()
    return entry


def train(x, days, t, dest, execution=False):
    bars = x
    x = (
        x[
            [
                "trade_date",
                "ts_code",
                "prev_close",
                "open",
                "p935",
                "close",
                "limit_up",
                "st",
                f"p{t}",
            ]
        ]
        .loc[:, lambda a: ~a.columns.duplicated()]
        .copy()
    )
    x["price"] = x[f"p{t}"]
    y, known = labels(x, days)
    f = features(x)
    if execution:
        executable_targets(bars, x, y, f.index, t)
    pred = []
    for start, stop in zip(CUTS, CUTS[1:]):
        ix = f.index[known.loc[f.index].lt(start)]
        assert len(ix) and known.loc[ix].max() < start
        models = fit(f.loc[ix], y.loc[ix], threads=4)
        test = x[x.trade_date.between(start, stop, inclusive="left")]
        q = score(test, models)
        pred.append(q.assign(known=known.loc[ix].max(), train_size=len(ix), cut=start))
    result = pd.concat(pred)
    result.to_parquet(dest / f"pred{t}.parquet")
    print(t, len(result), flush=True)
    return result


def opening():
    from dh.data.duck import connect
    from dh.research.integrated import DERIVED_DIR

    cols = []
    for t, slot in [(40, 940), (60, 1000)]:
        cols.append(f"max(close) filter(minute_no={t}) as p{slot}")
        for j in (2, 3):
            cols.extend(
                f"max({k}) filter(minute_no={t+j}) as {k}{slot+j}"
                for k in ("low", "high", "vol", "amount")
            )
    with connect(4) as c:
        a = c.execute(
            f"""select ts_code,dt as trade_date,{','.join(cols)}, count(*)-count(distinct minute_no) duplicates
          from '{(DERIVED_DIR/'timed_v6/opening.parquet').as_posix()}'
          where dt>='20250701' and minute_no in (40,42,43,60,62,63) group by 1,2"""
        ).df()
    if a.duplicates.any():
        raise ValueError("Duplicate opening minutes")
    return a


def funnel(dest, starts, five):
    """Deduplicate event starts across slots. No labels enter score or select."""
    rows = []
    for period, slots in [("am", AM), ("pm", PM), ("both", AM + PM)]:
        scored = set()
        top = set()
        approved = set()

        def keys(x):
            return set(zip(x.ts_code, x.trade_date))

        for t in slots:
            z = pd.read_parquet(dest / f"pred{t}.parquet")
            if not (z.known < z.cut).all():
                raise ValueError("training overlap")
            scored.update(keys(z) & starts)
            top.update(keys(z.groupby("trade_date").head(2)) & starts)
            approved.update(keys(select(z)) & starts)
        for size, universe in [(3, starts), (5, five)]:
            rows.append(
                dict(
                    period=period,
                    streak=size,
                    total=len(universe),
                    candidates=len(scored & universe),
                    top2=len(top & universe),
                    threshold=len(approved & universe),
                )
            )
    pd.DataFrame(rows).to_csv(dest / "funnel.csv", index=False)


def run(path, out, mode="price"):
    if mode not in ("price", "execution"):
        raise ValueError("unknown target")
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    x = pd.read_parquet(path).rename(
        columns={"pre_close": "prev_close", "up_limit": "limit_up"}
    )
    x = x.merge(opening(), on=["ts_code", "trade_date"], how="left", validate="1:1")
    x.sort_values(["trade_date", "ts_code"], inplace=True)
    assert not x.dup.fillna(0).gt(0).any()
    days = sorted(x.trade_date.unique())
    dates = [d for d in days if d >= CUTS[0]]
    boards, starts = events(dates)
    ix = {d: i for i, d in enumerate(dates)}
    five = {
        (c, d)
        for c, d in starts
        if ix[d] + 4 < len(dates)
        and all(boards.get((c, dates[ix[d] + j])) == j + 1 for j in (3, 4))
    }
    picks, needed = {}, set()
    for t in (*AM, 1015, 1415, *PM):
        z = train(x, days, t, dest, execution=mode == "execution")
        for k in (0.006, 0.008, 0.01):
            a = select(z, k)
            picks[t, (k,)] = a.groupby("trade_date").ts_code.agg(list).to_dict()
            needed.update(a.ts_code)
    funnel(dest, starts, five)
    data = dates, x[x.ts_code.isin(needed)].set_index(["trade_date", "ts_code"]), picks
    rows = []
    for slots in [
        AM + PM,
        AM,
        PM,
        (935, 940),
        (935, 1000),
        AM + (1015,) + PM,
        AM + (1015, 1415) + PM,
    ]:
        for k in (0.008, 0.006, 0.01):
            for stress in [False, True]:
                rows.append(simulate(data, slots, (k,), stress, starts, five=five))
        rows.append(simulate(data, slots, (0.008,), False, starts, cost=2, five=five))
        if slots == AM:
            rows.append(
                simulate(
                    data, slots, (0.008,), False, starts, exit_slot=1430, five=five
                )
            )
        pd.DataFrame(rows).to_csv(dest / "comparison.csv", index=False)
        print(slots, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
