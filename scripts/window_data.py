"""Offline price-only research inputs. No network calls."""
from dh.data.duck import connect, src
from pathlib import Path
import sys

TIMES = (955, 1005, 1015, 1415, 1430, 1445, 1450)


def build(dest):
    with connect(5) as c:
        c.execute("set memory_limit='10GB'; set preserve_insertion_order=false")
        cols = []
        for t in (935, *TIMES):
            cols.append(f"max(close) filter(t={t}) as p{t}")
            for j in (2, 3):
                for k in ("low", "high", "vol", "amount"):
                    cols.append(f"max({k}) filter(t={t+j}) as {k}{t+j}")
        slots = [t+j for t in (935, *TIMES) for j in (0, 2, 3)]
        cache=dest.with_suffix(".bars.parquet")
        if not cache.exists():
            c.execute(f"""copy (select * from (select ts_code,replace(left(trade_time,10),'-','') trade_date,
          cast(replace(substr(trade_time,12,5),':','') as int) t,close,low,high,vol,amount
          from {src('stk_mins')} where freq='1min' and trade_time>='2025-07-01'
          and trade_time<'2026-12-26' and (ts_code like '00%.SZ' or ts_code like '60%.SH' )) where t in {tuple(slots)})
            to '{cache.as_posix()}' (format parquet)""")
        c.execute(f"""copy (
        with m as (select * from '{cache.as_posix()}'),
        bars as (select ts_code,trade_date,{','.join(cols)},count(*)-count(distinct t) dup
          from m where t in {tuple(slots)} group by 1,2)
        select d.ts_code,d.trade_date,d.open,d.pre_close,d.close,u.up_limit,u.down_limit,
          st.ts_code is not null as st,b.* exclude(ts_code,trade_date)
        from {src('daily')} d
        left join bars b using(ts_code,trade_date)
        left join {src('stk_limit')} u using(ts_code,trade_date)
        left join {src('stock_st')} st using(ts_code,trade_date)
        where d.trade_date between '20250701' and '20261225'
          and (d.ts_code like '00%.SZ' or d.ts_code like '60%.SH'))
        to '{dest.as_posix()}' (format parquet, compression zstd)""")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
