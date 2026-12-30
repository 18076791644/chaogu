"""Exploratory replacement for 20% of the morning rank, after the primary freeze."""

import pandas as pd
import numpy as np
from .rules import from_snapshot
from .source import db


def replacement(out):
    days = pd.read_parquet(out / "cal.parquet").dt.tolist()
    x = from_snapshot(pd.read_parquet(out / "morning.parquet"))
    x = x[
        x.heat.ge(0.8)
        & x.gain.between(-0.03, 0.04)
        & x.trend
        & x.bounce.ge(0.01)
        & x.change5.lt(0.08)
        & x.relative.gt(0)
    ].copy()
    x["end"] = x.dt.map(dict(zip(days, days[1:])))
    factors = "relative bounce change5 distance circ_mv cash5".split()
    ranks = x.groupby("dt")[factors].rank(pct=True).fillna(0.5)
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
        cut = days[days.index(g.dt.min()) - 5]
        train = x[x.end.fillna("99999999").lt(cut) & x.y.notna()]
        assert train.end.max() < cut
        y = train.y.clip(-0.1, 0.1)
        y = y - y.groupby(train.dt).transform("mean")
        X = ranks.loc[train.index].to_numpy() - 0.5
        w = np.linalg.solve(X.T @ X + 100 * np.eye(len(factors)), X.T @ y.to_numpy())
        logs.append(
            dict(q=str(q), cut=cut, last=train.end.max(), **dict(zip(factors, w)))
        )
        x.loc[g.index, "learned"] = (ranks.loc[g.index].to_numpy() - 0.5) @ w
    x = x[x.dt >= "20250701"].copy()
    x["score"] = 0.8 * x.leader + 0.2 * x.groupby("dt").learned.rank(pct=True)
    pd.DataFrame(logs).to_csv(out / "alternative.csv", index=False)
    return x.sort_values(
        ["dt", "score", "ts_code"], ascending=[True, False, True]
    ).drop_duplicates("dt")
