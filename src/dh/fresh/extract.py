"""Raw quote proxies and execution bars. Never read a model or prior account."""

from pathlib import Path
import sys
from dh.data.duck import connect, glob

TIMES = (935, 1000, 1430, 1450)


def extract(dest):
    dest.mkdir(exist_ok=True, parents=True)
    with connect(6) as c:
        c.execute(
            "set memory_limit='7GB'; set preserve_insertion_order=false; pragma disable_progress_bar"
        )
        for name in ("daily", "stk_limit", "stk_mins"):
            path = glob(name).replace("'", "''")
            c.execute(
                f"create view {name} as select * from read_parquet('{path}',hive_partitioning=false)"
            )
        c.execute(
            f"""copy (select d.ts_code,trade_date dt,d.open,d.close,d.pre_close,d.high,d.low,
        d.amount*1000 cash,l.up_limit up_px,l.down_limit down_px
        from daily d left join stk_limit l using(ts_code,trade_date)
        where trade_date between '20240101' and '20261225' and
        (ts_code like '60%.SH' or ts_code like '00%.SZ'))
        to '{(dest/'days.parquet').as_posix()}' (format parquet)"""
        )
        print("days complete", flush=True)
        times = tuple(t + i for t in TIMES for i in (0, 2, 3))
        c.execute(
            f"""copy (select ts_code,replace(left(trade_time,10),'-','') dt,
          cast(replace(substr(trade_time,12,5),':','') as int) hhmm,
          close,low,high,vol,amount from stk_mins where freq='1min' and trade_time>='2024-07-01'
          and trade_time<'2026-12-26' and (ts_code like '60%.SH' or ts_code like '00%.SZ')
          and cast(replace(substr(trade_time,12,5),':','') as int) in {times})
          to '{(dest/'quotes.parquet').as_posix()}' (format parquet)"""
        )
        print("minutes complete", flush=True)


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
