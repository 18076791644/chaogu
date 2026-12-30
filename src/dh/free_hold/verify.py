"""Round-trip simulated Tencent price updates, plus a separate live-source check."""

import pandas as pd
import numpy as np
from .live import infer
from .fit import pool_rows
from .source import db
from .rules import from_snapshot, select


def synthetic(out, day, em=True):
    cal = pd.read_parquet(out / "cal.parquet")
    prev = cal.set_index("dt").loc[day, "prev"]
    with db() as c:
        c.read_parquet(str(out / "raw.parquet")).create_view("r")
        c.read_parquet(str(out / "bars.parquet")).create_view("b")
        close = c.execute("select * from r where dt=?", [prev]).df()
        q = c.execute(
            """select ts_code,minute_no,b.high hi,b.low lo,b.close price,r.open,r.pre_close prev_close,r.up_limit limit_up,r.down_limit limit_down,
  sum(b.amount) over w amount_yuan,sum(b.vol) over w /100 volume,r.is_st
  from b join r using(ts_code,dt) where dt=? and minute_no<=60 window w as(partition by ts_code order by minute_no)""",
            [day],
        ).df()
    close["quote_time"] = prev + "150000"
    close["name"] = np.where(close.is_st, "ST", "ordinary")
    close["float_mv"] /= 1e8
    close["volume"] = close.units / 100
    previous = close.rename(
        columns=dict(
            close="price",
            amount="amount_yuan",
            pre_close="prev_close",
            up_limit="limit_up",
            down_limit="limit_down",
            turnover_ratio="turnover",
        )
    )
    q["name"] = np.where(q.is_st, "ST", "ordinary")
    q["high"] = q["low"] = q["float_mv"] = q["turnover"] = np.nan
    ticks = []
    for key, second in [("hi", "10"), ("lo", "25"), ("price", "59")]:
        ticks.append(
            q.assign(
                price=q[key],
                quote_time=day + "09" + (q.minute_no - 1).astype(str) + second,
            )
        )
    index = dict(
        ts_code="000001.SH",
        quote_time=prev + "150000",
        price=pd.read_parquet(
            out / "index.parquet", filters=[("dt", "=", prev)]
        ).close.item(),
    )
    return (
        previous.to_dict("records"),
        pd.concat(ticks, ignore_index=True),
        index,
        close.set_index("ts_code").sector.to_dict(),
        pool_rows().query("trade_date==@prev").copy() if em else None,
    )


def check(out, day, em=True, clock=60):
    args = list(synthetic(out, day, em))
    if clock == 35:
        args[1] = args[1][args[1].minute_no <= 35]
    a, m, b, e, plan, scope = infer(out, day, *args, clock=clock)
    source = "em" if em else "qq"

    def read(name):
        return pd.read_parquet(out / name, filters=[("dt", "=", day)])

    def compare(x, y, cols):
        x = x.sort_values("ts_code")
        y = y.sort_values("ts_code")
        assert x.ts_code.tolist() == y.ts_code.tolist(), (
            day,
            cols,
            len(x),
            len(y),
            list(set(x.ts_code) ^ set(y.ts_code))[:4],
        )
        np.testing.assert_allclose(
            x[cols].to_numpy(),
            y[cols].to_numpy(),
            rtol=1e-10,
            atol=1e-12,
            err_msg=str(cols),
        )

    compare(
        a,
        read(source + "/first.parquet"),
        ["p_prior", "p_seal", "p_break", "p_premium"],
    )
    compare(e, read(source + "/exit.parquet"), ["p_exit"])
    compare(m, select(from_snapshot(read("morning.parquet")), "surge"), ["leader"])
    if clock == 60:
        compare(b, read("breakout/ten.parquet"), ["p_fill", "p_profit", "p_loss"])
    for actual, suffix in [(plan, ""), (scope, "_scope")]:
        y = pd.read_csv(out / (source + suffix) / "decisions.csv", dtype={"dt": str})
        compare(actual, y[(y.dt == day) & (y.decision <= clock)], ["decision"])
    return day, source, len(a), len(m), len(b), len(e), len(plan), len(scope)
