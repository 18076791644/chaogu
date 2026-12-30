"""QQ first-board models. The daily context ends at the previous close."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from dh.free_hold.fit import START, KEY, attach, labels, fields, fit_model, score
from dh.free_hold.source import db

STATE = Path("../audit_free/bridge/state")
CHIPS = Path("../audit_free/route_b/chips.parquet")
DEV = "20251231"
END = "20261225"
QUALITY = ["t_board", "range_pct", "gap", "pullback", "late_return", "volume_share"]
COST = ["free_winner_rate", "free_chip_conc"]
VARIANTS = {
    "units": [],
    "calendar": [],
    "quality": QUALITY,
    "chips": COST,
    "both": QUALITY + COST,
}
KNOWN = {"prior": "known", "seal": "dt", "break": "dt", "premium": "nxt"}


def read(name, end, begin="20240101", columns=None, root=STATE):
    return pd.read_parquet(
        root / (name + ".parquet"),
        filters=[("dt", ">=", begin), ("dt", "<=", end)],
        columns=columns,
    )


def context(raw, cal, snap):
    with db() as c:
        for k, v in dict(raw=raw, cal=cal, snap=snap).items():
            c.register(k, v)
        return c.execute(
            """
        with dates as (select dt,prev,row_number() over(order by dt) i from cal),
        d as (select r.*,i,close=up_limit and not is_st board,
          units/avg(units) over(partition by ts_code order by i rows between 5 preceding and 1 preceding) ratio
          from raw r join dates using(dt)),
        h as (select ts_code,dt,sector,board,units,
          (board and open=up_limit and low<up_limit)::int t_board,
          sum(board::int) over(partition by ts_code order by i range between 60 preceding and 1 preceding) clean60,
          bool_or((ratio>=2 and high-greatest(open,close)>=.04*pre_close)
           or (turnover_ratio>=15 and close<=open*.95))
           over(partition by ts_code order by i range between 4 preceding and current row) trap
          from d),
        j as (select s.ts_code,s.dt,sector,t_board,units,clean60,trap,
          board and px35<=.93*s.pre_close as crash,
          px35*vol35<cash35 as weak, px35<=.98*hi35 as fade
          from snap s join dates a using(dt) join h on h.ts_code=s.ts_code and h.dt=a.prev
          where n35=5)
        select * exclude(sector,crash),sector is not null and
          bool_or(crash) over(partition by dt,sector) contagion from j
        """
        ).df()


def batch_context(end):
    cal = read("cal", end)
    with db() as c:
        for k in ["raw", "snap"]:
            c.read_parquet(str(STATE / (k + ".parquet"))).create_view(k)
        snap = c.execute(
            """select ts_code,dt,n35,px35,hi35,vol35,cash35,pre_close
        from snap join raw using(ts_code,dt) where dt between '20250201' and ?""",
            [end],
        ).df()
    return context(read("raw", cal.prev.iloc[-1]), cal, snap)


def features(a, ctx, chips):
    x = a.merge(ctx, on=KEY, validate="1:1").merge(
        chips[KEY + COST].rename(columns={"dt": "prev"}),
        on=["ts_code", "prev"],
        how="left",
        validate="m:1",
    )
    if len(x) != len(a):
        raise ValueError("missing five minute context")
    x["pct_chg"] = x.pct_chg.round(2)
    x["float_mv"] = (x.float_mv / 1e6).round() * 1e6
    x["turnover_ratio"] = (
        100 * x.units * x.close / x.float_mv.replace(0, np.nan)
    ).round(2)
    x["pullback"] = x.px35 / x.hi35 - 1
    x["volume_share"] = x.vol35 / x.units.replace(0, np.nan)
    return x


def inputs(x, mode):
    z = x.copy()
    if mode != "units":
        z["cnt_u_60d"] = z.clean60
    return z


def train(dest, end, modes):
    ctx = batch_context(end)
    ctx.to_parquet(dest / "context.parquet", index=False)
    a, ex = attach(read("boards", end, "20250201"), None)
    labels(a, ex, STATE)
    x = features(a, ctx, pd.read_parquet(CHIPS, filters=[("dt", "<", end)]))
    logs = []
    for mode in sorted(set(modes) - {"original", "off"}):
        folder = dest / mode
        folder.mkdir()
        z = inputs(x, mode)
        for head, known in KNOWN.items():
            cols = list(dict.fromkeys(fields(False)[head] + VARIANTS[mode]))
            for month, g in z[z.dt >= START].groupby(z.dt.str[:6]):
                cut = month + "01"
                tr = z[
                    (z.dt < cut) & (z[known].fillna("99999999") < cut) & z[head].notna()
                ]
                assert len(tr) >= 300 and tr[known].max() < cut
                fit_model(
                    folder, month, head, tr, cols, tr[head], head in ("seal", "break")
                )
                z.loc[g.index, "p_" + head] = score(folder, month, head, g)
                z.loc[g.index, "ref_" + head] = tr[head].mean()
                logs.append(
                    dict(
                        mode=mode,
                        head=head,
                        cut=cut,
                        last=tr[known].max(),
                        n=len(tr),
                        ref=tr[head].mean(),
                    )
                )
        z.loc[
            z.dt >= START,
            KEY + ["gain"] + [p + k for k in KNOWN for p in ("p_", "ref_")],
        ].to_parquet(folder / "scores.parquet", index=False)
        print(mode, flush=True)
    pd.DataFrame(logs).to_csv(dest / "folds.csv", index=False)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir()
    train(dest, DEV, VARIANTS)
