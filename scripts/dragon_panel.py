"""Research features from completed boards and opening minutes only."""

import sys
import pandas as pd
from dragon_data import ROOT, TRAIN, CUT, DEV, LOCK, TEST, END, conn
from dh.free_v4.path import summarize
from dh.free_v3.model import STATE
from dh.free_hold.rules import trend_flags


def stages(test):
    return ["train", "dev"] + (["test"] if test else [])


def view(c, stage):
    for k, pattern in [
        ("d", "daily.parquet"),
        ("cal", "cal.parquet"),
        ("am", "am*.parquet"),
        ("cnt", "counts*.parquet"),
        ("ticks", "path*.parquet"),
    ]:
        c.read_parquet(
            [str(f) for s in stage for f in (ROOT / s).glob(pattern)]
        ).create_view(k)


def build(test=False):
    if test:
        from dragon_dev import verify

        verify()
    start, end = (TEST, END) if test else (TRAIN, LOCK)
    out = ROOT / ("test" if test else "dev")
    with conn() as c:
        view(c, stages(test))
        p = summarize(c, end)
        c.register("p", p)
        c.execute("create temp table path as select * from p")
        c.read_parquet(str(STATE / "raw.parquet")).create_view("sw")
        c.execute(
            f"""create temp table universe as
    select a.ts_code,a.dt,a.prev,a.pre_close,a.open,a.up_limit,a.open/a.pre_close-1 gap,
    b.sealed,b.height,b.oneprice,b.cash prev_cash,z.sector
    from d a join d b on a.ts_code=b.ts_code and a.prev=b.dt
    left join sw z on z.ts_code=b.ts_code and z.dt=b.dt and z.dt<'{end}'
    where a.dt between '{start}' and '{end}' and not a.is_st and a.open>0"""
        )
        c.execute(
            """create temp table sentiment as with hist as (
   select dt,countif(sealed) n,countif(sealed)/nullif(countif(touched),0) seal,
   countif(height>=2) promoted,max(height) space,
   countif(close>pre_close)/nullif(countif(close<>pre_close),0) breadth
   from d where not is_st group by dt), y as (
   select *,promoted/nullif(lag(n) over(order by dt),0) advance_rate from hist),
   g as (select dt,prev,avg(gap) filter(sealed) premium,avg(gap) filter(height>=2) multi
   from universe group by dt,prev)
   select g.dt,premium,multi,y.seal,y.advance_rate,y.space,y.breadth from g join y on y.dt=g.prev"""
        )
        idx = c.execute(
            """select trade_date dt,close from 'E:/tigerboard_data/clean/index_daily.parquet' where ts_code='000001.SH' and trade_date between '20220101' and ? order by dt""",
            [end],
        ).df()
        index = trend_flags(idx.set_index("dt").close).confirm
        a = c.execute(
            """with m as (select ts_code,dt,max(n) n from cnt where t0='09:30' and t1='15:00' group by 1,2)
     select left(dt,6) ym,count(distinct dt) sessions,count(*) expected,countif(n=241) complete from d left join m using(ts_code,dt)
     where units>0 and dt between ? and ? group by 1 order by 1""",
            [start, end],
        ).df()
        a.to_csv(out / "coverage.csv", index=False, lineterminator="\n")
        time = int((ROOT / "clock.txt").read_text())
        times = range(max(31, time - 1), max(34, time + 2))
        for minute in times:
            dt0 = DEV if not test and minute != time else start
            g = c.execute(
                f"""with a as (
    select ts_code,dt,max(close) filter(t={minute}) px,max(high) peak,min(low) floor_px,sum(vol) vol,sum(amount) cash
    from am where t between 31 and {minute} and dt between '{dt0}' and '{end}' group by 1,2
    having count(*)={minute-30} and count(distinct t)={minute-30} and sum(vol)>0 and sum(amount)>0),
    full_m as (select *,px/pre_close-1 gain,px*vol/cash-1 support,px/open-1 rise,cash/nullif(prev_cash,0) turnover,
      px/peak-1 fade from a join universe using(ts_code,dt)),
    m as (select *,avg(gain) over(partition by dt,sector) sector_gain,avg(gain) over(partition by dt) market_gain from full_m)
    select m.*,p.first_touch,p.reopen,p.locked_share,b.oneprice prior_one,p1.first_touch prior_touch,
     y.premium,y.multi,y.seal,y.advance_rate,y.space,y.breadth from m
     left join path p using(ts_code,prev)
     left join d z on z.ts_code=m.ts_code and z.dt=m.prev
     left join d b on b.ts_code=m.ts_code and b.dt=z.prev
     left join path p1 on p1.ts_code=m.ts_code and p1.prev=z.prev
     join sentiment y on y.dt=m.dt where m.height in (1,2) order by m.dt,m.ts_code"""
            ).df()
            g["index_gate"] = g.prev.map(index).fillna(False)
            g["slope"] = g.gain - g.gap
            g["link"] = (g.sector_gain - g.market_gain).where(g.sector.notna(), 0)
            g["minute"] = minute
            assert not g.duplicated(["ts_code", "dt"]).any()
            g.to_parquet(out / f"panel{minute}.parquet", index=False)
            print(minute, len(g), g.dt.min(), g.dt.max(), flush=True)


if __name__ == "__main__":
    build(sys.argv[1] == "test")
