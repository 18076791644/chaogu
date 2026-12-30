"""Materialize only raw, whitelisted fields. Snapshots never see a later minute."""

import sys
from pathlib import Path
from .source import db, raw


def prepare(out):
    with db() as c:
        for (
            k
        ) in "daily stk_limit stock_st stock_basic daily_basic trade_cal index_daily".split():
            raw(c, k)
        c.execute(
            """copy (select cal_date dt,pretrade_date prev,lead(cal_date) over(order by cal_date) nxt
  from trade_cal where exchange='SZSE' and is_open=1 and cal_date between '20240101' and '20261225' order by dt) to ?""",
            [str(out / "cal.parquet")],
        )
        c.execute(
            """copy (select trade_date dt,close from index_daily where ts_code='000001.SH' and trade_date between '20240101' and '20261225' order by dt) to ?""",
            [str(out / "index.parquet")],
        )
        c.execute(
            """copy (select d.ts_code,d.trade_date dt,d.open,d.close,d.low,d.high,d.pre_close,d.vol*100 units,d.amount*1000 amount,
  l.up_limit,l.down_limit,b.circ_mv*1e4 float_mv,b.turnover_rate turnover_ratio,s.industry sector,st.trade_date is not null is_st
  from daily d join stk_limit l using(ts_code,trade_date) left join daily_basic b using(ts_code,trade_date)
  left join stock_basic s using(ts_code) left join (select distinct ts_code,trade_date from stock_st) st using(ts_code,trade_date)
  where (d.ts_code like '60%.SH' or d.ts_code like '00%.SZ') and d.trade_date between '20240101' and '20261225' and d.close>0 and d.pre_close>0
  order by dt,d.ts_code) to ? (format parquet,compression zstd)""",
            [str(out / "raw.parquet")],
        )
        c.read_parquet(str(out / "bars.parquet")).create_view("m")
        fields = []
        for t in (35, 45, 60):
            for name, expr in dict(
                px=f"max(case when minute_no={t} then close end)",
                cash="sum(amount)",
                vol="sum(vol)",
                hi="max(high)",
                lo="min(low)",
                n="count(*)",
            ).items():
                fields.append(f"{expr} filter(minute_no<={t}) {name}{t}")
        c.execute(
            """copy (select ts_code,dt,"""
            + ",".join(fields)
            + """,
  sum(amount) filter(minute_no between 36 and 40)/nullif(sum(vol) filter(minute_no between 36 and 40),0) vw36,
  min(low) filter(minute_no between 36 and 40) lo36,max(high) filter(minute_no between 36 and 40) hi36,
  count(*) filter(minute_no between 36 and 40) n36
  from m group by 1,2 having count(*)=count(distinct minute_no) order by dt,ts_code) to ? (format parquet,compression zstd)""",
            [str(out / "snap.parquet")],
        )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
