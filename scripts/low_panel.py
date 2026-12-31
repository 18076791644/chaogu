"""Point-in-time panels. Read no observations beyond the stage boundary."""

import sys
import pandas as pd
import numpy as np
from dh.free_v3.model import STATE, CHIPS, DEV, END, START, KEY, db
from low_coverage import OUT


def bars(c, end):
    files = [str(p) for p in (OUT / "dev").glob("early*.parquet")] + [
        str(STATE / "bars.parquet"),
        str(STATE / "execution66.parquet"),
    ]
    c.read_parquet(files).create_view("allbars")
    c.execute(f"create view bars as select * from allbars where dt<='{end}'")


def heat(x):
    x = x.copy()
    x["active"] = x.groupby("dt").cash.rank(pct=True) > 0.97
    x["strong"] = x.gain.round(10) > 0.02
    s = (
        x.groupby(["dt", "sector"])
        .agg(
            money=("cash", "sum"),
            active=("active", "sum"),
            boards=("sealed", "sum"),
            rise=("gain", "mean"),
            leaders=("strong", "mean"),
            n=("gain", "size"),
        )
        .reset_index()
    )
    s = s[s.n >= 8].copy()
    s["heat"] = (
        s.groupby("dt")[["money", "active", "boards", "rise", "leaders"]]
        .rank(pct=True)
        .mean(axis=1)
    )
    s["heat"] = s.groupby("dt").heat.rank(pct=True)
    return s[["dt", "sector", "heat"]]


def prepare(stage):
    test = stage == "test"
    if test:
        from low_book import verify

        verify()
    end = END if test else DEV
    root = OUT / stage
    path = pd.concat(
        [
            pd.read_parquet(OUT / k / "summary.parquet")
            for k in (["dev", "test"] if test else ["dev"])
        ]
    )
    assert not path.duplicated(["ts_code", "prev"]).any()
    with db() as c:
        bars(c, end)
        c.register("path", path)
        for k in ["raw", "cal", "events", "history"]:
            c.read_parquet(str(STATE / (k + ".parquet"))).create_view("src_" + k)
        c.read_parquet(str(CHIPS)).create_view("chips")
        c.execute(
            f"""create temp table prior as
        with seed as (select ts_code,count(*) initial_age from 'E:/tigerboard_data/clean/daily.parquet' where trade_date<'20240101' group by 1),
        series as (select r.*,h.norm,coalesce(initial_age,0)+row_number() over w age,
        lag(r.close=r.up_limit) over w was_board,
        r.units/nullif(avg(r.units) over(w rows between 5 preceding and 1 preceding),0) ratio,
        h.norm>avg(h.norm) over v+2*stddev_pop(h.norm) over v breakout
        from src_raw r join (select ts_code,dt,adj*close norm from src_history where dt<='{end}') h using(ts_code,dt)
        left join seed using(ts_code) where r.dt<='{end}'
        window w as(partition by r.ts_code order by r.dt),v as(partition by r.ts_code order by r.dt rows between 19 preceding and current row))
        select *,bool_or((ratio>=2 and high-greatest(open,close)>=.04*pre_close)
        or (turnover_ratio>=15 and close<=open*.95)) over(partition by ts_code order by dt rows between 4 preceding and current row) trap
        from series"""
        )
        c.execute(
            f"""create temp table universe as
        select d.ts_code,d.dt,a.prev,p.sector,p.close=p.up_limit sealed,
        d.pre_close,d.open,d.up_limit,p.age,p.float_mv
        from prior d join src_cal a on d.dt=a.dt join prior p on p.ts_code=d.ts_code and p.dt=a.prev
        where d.dt between '20240201' and '{end}' and not d.is_st and d.open>0 and p.age>=120
        and d.up_limit/d.pre_close between 1.09 and 1.11"""
        )
        c.execute(
            f"""create temp table strong as
        select p.ts_code,p.dt prev,p.breakout,b.volume_ratio vr,p.trap,f.first_touch,f.reopen,f.locked_share,
        z.free_support_5,coalesce(e.discount or e.reduced or e.abnormal,false) bad
        from prior p join path f on f.ts_code=p.ts_code and f.prev=p.dt
        left join 'E:/tigerboard_data/clean/daily_basic.parquet' b on b.ts_code=p.ts_code and b.trade_date=p.dt
        left join chips z on z.ts_code=p.ts_code and z.dt=p.dt
        left join src_events e on e.ts_code=p.ts_code and e.prev=p.dt
        where p.close=p.up_limit and not p.was_board and not p.is_st and p.low<p.up_limit
        and f.first_touch<=60 and f.reopen<=2 and p.dt<'{end}'"""
        )
        times = [35, 45, 34, 36] if test else [35, 45, 32]
        for t in times:
            begin = (
                "20260101"
                if test and t in [35, 45]
                else ("20250701" if t in [32, 34, 36] else "20240201")
            )
            c.execute(
                f"""create or replace temp table snap as
            with s as (select ts_code,dt,minute_no,close,high,amount,vol,
             sum(amount) over w/nullif(sum(vol) over w,0) vw from bars where minute_no between 31 and {t}
             and dt>='{begin}' window w as(partition by ts_code,dt order by minute_no))
            select ts_code,dt,max(close) filter(minute_no={t}) px,max(high) peak,sum(amount) cash,sum(vol) volume,
            min(close) filter(minute_no>=43) minred,min(close-vw) filter(minute_no>=43) edge45
            from s group by 1,2 having count(*)={t-30} and count(distinct minute_no)={t-30} and sum(vol)>0 and sum(amount)>0"""
            )
            a = c.execute(
                """select dt,sector,sealed,cash,round(px/pre_close-1,10) gain from snap join universe using(ts_code,dt) order by dt,ts_code"""
            ).df()
            h = heat(a)
            x = c.execute(
                """select *,px/pre_close-1 gain,open/pre_close-1 gap,px*volume/cash-1 support,
             px/open-1 bounce from snap join universe using(ts_code,dt) join strong using(ts_code,prev)
             where sealed and px<up_limit and cash>=5000000 and px*volume>=cash-1e-6
             and not (peak>=up_limit and px<=peak*.95) order by dt,ts_code"""
            ).df()
            x = x.merge(h, on=["dt", "sector"], how="left", validate="m:1")
            x["minute"] = t
            assert not x.duplicated(KEY).any()
            x.to_parquet(root / f"p{t}.parquet", index=False)
            print(stage, t, len(x), flush=True)


if __name__ == "__main__":
    prepare(sys.argv[1])
