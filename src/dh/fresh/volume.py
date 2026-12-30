"""Cumulative quotes from the first minute through each checkpoint, never later."""

from pathlib import Path
import sys
from dh.data.duck import connect, glob
from .extract import TIMES


def build(out):
    with connect(5) as c:
        c.execute(
            "set memory_limit='8GB';set preserve_insertion_order=false;pragma disable_progress_bar"
        )
        c.execute(
            f"""create view source as select ts_code,left(trade_time,10) dt,
          cast(replace(substr(trade_time,12,5),':','') as int) t,high,low,vol,amount
          from read_parquet('{glob("stk_mins")}',hive_partitioning=false)
          where freq='1min' and trade_time>='2024-08-01' and trade_time<'2026-12-26'
          and (ts_code like '60%.SH' or ts_code like '00%.SZ')"""
        )
        cols = []
        for t in TIMES:
            for k, agg in [
                ("high", "max"),
                ("low", "min"),
                ("vol", "sum"),
                ("amount", "sum"),
                ("t", "count"),
            ]:
                cols.append(f"{agg}({k}) filter(t<={t}) {k}{t}")
        c.execute(
            f"""copy (select ts_code,replace(dt,'-','') dt,{','.join(cols)}
          from source where (t between 931 and 1130 or t between 1301 and 1450)
          group by ts_code,source.dt) to '{(out/'cumulative.parquet').as_posix()}' (format parquet,compression zstd)"""
        )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
