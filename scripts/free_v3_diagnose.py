"""One-way diagnostic on four archived columns. Never imported by model code."""

import duckdb
import numpy as np
import pandas as pd

with duckdb.connect() as c:
    c.execute("set threads=4")
    z = c.execute(
        """
    with days as (select dt,prev,row_number() over(order by dt) i from '../audit_free/bridge/state/cal.parquet'),
    r as (select *,close=up_limit u from '../audit_free/bridge/state/raw.parquet' join days using(dt)),
    h as (select ts_code,dt,units,close,
    sum(u::int) over w regular,
sum((u and not is_st)::int) over(partition by ts_code order by i range between 60 preceding and 1 preceding) market_clean,
sum((u and not is_st and dt>='20250101')::int) over(partition by ts_code order by i range between 60 preceding and 1 preceding) jan,
sum((u and not is_st)::int) over(partition by ts_code order by i range between 59 preceding and 1 preceding) shorter,
    sum((u and not is_st)::int) over w nost,
    sum((u and close/pre_close>=1.095)::int) over w large,
    sum(u::int) over(partition by ts_code order by i range between 60 preceding and 1 preceding) market_days
    from r window w as(partition by ts_code order by dt rows between 60 preceding and 1 preceding))
    select a.dt,a.float_mv mv,a.turnover_ratio tr,a.pct_chg pct,a.cnt_u_60d n,
    b.float_mv mv2,b.turnover_ratio tr2,b.pct_chg pct2,h.* exclude(ts_code,dt)
    from '../audit_free/autopsy/cached/first.parquet' a
    join '../audit_free/bridge/state/boards.parquet' b using(ts_code,dt)
    join h on h.ts_code=a.ts_code and h.dt=b.prev
    """
    ).df()
rows = []
for name, x, y in [
    ("mv", z.mv, z.mv2),
    ("mv_yuan", z.mv, z.mv2.round()),
    ("turn", z.tr, z.tr2),
    ("turn_2", z.tr, z.tr2.round(2)),
    ("turn_old_cap", z.tr, (100 * z.units * z.close / z.mv).round(2)),
    ("turn_raw_cap", z.tr2, (100 * z.units * z.close / z.mv2).round(4)),
    ("pct", z.pct, z.pct2),
    ("pct_2", z.pct, z.pct2.round(2)),
    *[
        (k, z.n, z[k])
        for k in [
            "regular",
            "nost",
            "market_clean",
            "jan",
            "shorter",
            "large",
            "market_days",
        ]
    ],
]:
    err = (x - y).abs()
    rows.append(
        dict(
            test=name,
            n=len(z),
            changed=(~np.isclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True)).sum(),
            median=err.median(),
            maximum=err.max(),
        )
    )
df = pd.DataFrame(rows)
print(df)
df.to_csv("docs/free-v3-diagnostics.csv", index=False)
print(
    z[z.n != z.market_clean].groupby(z.dt.str[:6]).size(),
    (z.mv - z.mv2).abs().quantile([0.75, 0.9, 0.95, 0.99]),
    ((z.mv / z.close).round() * z.close - z.mv).abs().describe(),
)
