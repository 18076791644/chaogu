"""Quarterly research control, no event scores or board weights."""

from pathlib import Path
import sys, pandas as pd, numpy as np
from dh.free_hold.source import db
from .portfolio import canonical
from dh.free_hold.fit import START

FACTORS = ["free_winner_rate", "free_support_5", "support", "location", "relative"]


def enrich(m, chips, bars):
    x = canonical(m)
    x = x.merge(
        chips.rename(columns={"dt": "prev"}),
        on=["ts_code", "prev"],
        how="left",
        validate="m:1",
    )
    b = (
        bars[bars.minute_no <= 35]
        .sort_values("minute_no")
        .groupby(["ts_code", "dt"])
        .agg(
            vol=("vol", "sum"),
            cash=("amount", "sum"),
            lo=("low", "min"),
            hi=("high", "max"),
        )
    )
    x = x.join(b, on=["ts_code", "dt"], validate="1:1")
    x["support"] = x.px * x.vol / x.cash.replace(0, np.nan) - 1
    x["location"] = (x.px - x.lo) / (x.hi - x.lo).replace(0, np.nan)
    ranks = x[FACTORS].round(9).groupby(x.dt).rank(pct=True).fillna(0.5)
    return x, ranks


def score_rank(g, ranks, w):
    x = g.copy()
    x["learned"] = ((ranks.to_numpy() - 0.5) @ w).round(13)
    x["total"] = 0.8 * x.leader + 0.2 * x.groupby("dt").learned.rank(pct=True)
    return x


def fit(root, chips):
    out = root
    days = pd.read_parquet(out / "cal.parquet").dt.tolist()
    x, ranks = enrich(
        pd.read_parquet(out / "morning.parquet"),
        pd.read_parquet(chips),
        pd.read_parquet(out / "bars.parquet", filters=[("minute_no", "<=", 35)]),
    )
    x.loc[x.dt >= START, FACTORS].notna().mean().to_csv(out / "coverage.csv")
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
        x.loc[g.index, ["learned", "total"]] = z[["learned", "total"]]
    pd.DataFrame(logs).to_csv(root / "ridge.csv", index=False)
    x[x.dt >= START].drop(columns=["y", "end"]).to_parquet(
        root / "ranked.parquet", index=False
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]), Path(sys.argv[2]))
