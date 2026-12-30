"""Previous-session path summaries from completed intraday bars."""

from pathlib import Path
import sys
from dh.free_hold.source import db
from dh.free_v3.model import STATE


def extract(dest):
    dest.mkdir()
    with db() as c:
        c.read_parquet(str(STATE / "raw.parquet")).create_view("daily")
        c.execute(
            """create temp table wanted as select ts_code,dt,up_limit from daily
            where dt between '20250101' and '20261224' and close=up_limit and not is_st"""
        )
        for folder in sorted(Path("E:/tigerboard_data/parquet/stk_mins").iterdir()):
            if not folder.is_dir() or folder.name < "202501":
                continue
            c.read_parquet(str(folder / "*.parquet")).create_view("ticks", replace=True)
            c.execute(
                """copy (select ts_code,dt,up_limit,substr(trade_time,12,5) tm,high,low,close,amount,vol
            from ticks join wanted using(ts_code) where freq='1min' and replace(left(trade_time,10),'-','')=dt)
            to ? (format parquet)""",
                [str(dest / (folder.name + ".parquet"))],
            )
            print(folder.name, flush=True)


def summarize(c, end):
    return c.execute(
        """with bars as (
    select *,substr(tm,1,2)::int*60+substr(tm,4,2)::int-570 t,
      lag(close) over(partition by ts_code,dt order by tm) last_px
    from ticks where dt<?)
    select ts_code,dt prev,min(t) filter(high>=up_limit) first_touch,
      min(t) filter(close>=up_limit) first_close,
      count(*) filter(last_px>=up_limit and low<up_limit) reopen,
      count(*) filter(close>=up_limit)/241 locked_share,
      sum(amount) filter(tm>='14:45')/nullif(sum(amount),0) tail_share,
      sum(amount) filter(tm='09:30')/nullif(sum(amount),0) opening_share
    from bars group by 1,2 having count(*)=241 and count(distinct tm)=241
    and min(tm)='09:30' and max(tm)='15:00'""",
        [end],
    ).df()


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
