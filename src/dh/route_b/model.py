"""Frozen scoring ladder. Cross sections use only eligible morning candidates."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
from dh.free_hold.rules import from_snapshot
from dh.free_hold.source import db
from dh.free_hold.account import plans, START, KEY
from .events import MASK, FLOW
from .train import CHIPS, chip_join

FACTORS = "relative bounce change5 distance circ_mv cash5".split() + CHIPS + FLOW


def enrich(m, chips, events):
    x = from_snapshot(m)
    x = x[
        x.heat.ge(0.8)
        & x.gain.between(-0.03, 0.04)
        & x.trend
        & x.bounce.ge(0.01)
        & x.change5.lt(0.08)
        & x.relative.gt(0)
    ]
    x = chip_join(x, chips).merge(
        events, on=["ts_code", "prev"], how="left", validate="m:1"
    )
    ranks = x.groupby("dt")[FACTORS].rank(pct=True).fillna(0.5)
    ranks[CHIPS[1]] = (
        x.groupby("dt")[CHIPS[1]].rank(pct=True, ascending=False).fillna(0.5)
    )
    x["flow"] = ranks[FLOW].mean(axis=1)
    x["confirm"] = ranks[CHIPS + FLOW].mean(axis=1)
    return x, ranks


def score_rank(x, ranks, weights):
    x = x.copy()
    x["learned"] = (ranks.to_numpy() - 0.5) @ np.asarray(weights)
    x["base"] = 0.8 * x.leader + 0.2 * x.groupby("dt").learned.rank(pct=True)
    x["total"] = 0.8 * x.base + 0.2 * x.confirm
    return x


def safe(x, events):
    risk = events.loc[events[MASK].any(axis=1), ["ts_code", "prev"]]
    return ~pd.MultiIndex.from_frame(x[["ts_code", "prev"]]).isin(
        pd.MultiIndex.from_frame(risk)
    )


def choose(a, m, b, flags, events, step, scope, before=False):
    if step >= 3 and before:
        m = m[safe(m, events)]
        b = b[safe(b, events)]
    score = (
        m.leader
        if step < 2
        else (0.8 * m.leader + 0.2 * m.flow if step < 4 else m.total)
    )
    top = (
        m.assign(score=score)
        .sort_values(["dt", "score", "ts_code"], ascending=[True, False, True])
        .drop_duplicates("dt")
    )
    p = plans(a, top, b, flags, original=scope)
    if step >= 3 and not before:
        pool = pd.concat([top[KEY + ["prev"]], b[KEY + ["prev"]]]).drop_duplicates(KEY)
        bad = pool[~safe(pool, events)]
        p = p[
            p.decision.eq(0)
            | ~pd.MultiIndex.from_frame(p[KEY]).isin(pd.MultiIndex.from_frame(bad[KEY]))
        ]
    return p


def fit(root):
    out = root / "base"
    days = pd.read_parquet(out / "cal.parquet").dt.tolist()
    x, ranks = enrich(
        pd.read_parquet(out / "morning.parquet"),
        pd.read_parquet(root / "chips.parquet"),
        pd.read_parquet(root / "events.parquet"),
    )
    factors = FACTORS
    x["end"] = x.dt.map(dict(zip(days, days[1:])))

    with db() as c:
        c.register("keys9", x[["ts_code", "dt", "end"]])
        for k in ["bars", "history"]:
            c.read_parquet(str(out / (k + ".parquet"))).create_view(k)
        labels = c.execute(
            """with prices as (select ts_code,dt,minute_no,b.close*adj px from bars b join history using(ts_code,dt) where minute_no in (31,36))
  select k.dt,k.ts_code,b.px/nullif(a.px,0)-1 y from keys9 k
  left join prices a on a.ts_code=k.ts_code and a.dt=k.dt and a.minute_no=36
  left join prices b on b.ts_code=k.ts_code and b.dt=k."end" and b.minute_no=31"""
        ).df()
    x = x.join(
        labels.set_index(["ts_code", "dt"]), on=["ts_code", "dt"], validate="1:1"
    )
    logs = []
    for q, g in x[x.dt >= "20250701"].groupby(pd.to_datetime(x.dt).dt.to_period("Q")):
        cut = days[
            days.index(next(d for d in days if d >= q.start_time.strftime("%Y%m%d")))
            - 5
        ]
        train = x[x.end.fillna("99999999").lt(cut) & x.y.notna()]
        assert train.end.max() < cut
        y = train.y.clip(-0.1, 0.1)
        y = y - y.groupby(train.dt).transform("mean")
        X = ranks.loc[train.index].to_numpy() - 0.5
        w = np.linalg.solve(X.T @ X + 100 * np.eye(len(factors)), X.T @ y.to_numpy())
        logs.append(
            dict(q=str(q), cut=cut, last=train.end.max(), **dict(zip(factors, w)))
        )
        z = score_rank(g, ranks.loc[g.index], w)
        x.loc[g.index, ["learned", "base", "total"]] = z[["learned", "base", "total"]]
    pd.DataFrame(logs).to_csv(root / "ridge.csv", index=False)
    x[x.dt >= START].drop(columns=["y", "end"]).to_parquet(
        root / "ranked.parquet", index=False
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
