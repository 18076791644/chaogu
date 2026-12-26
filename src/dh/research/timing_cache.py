"""Build 5-minute windows from local 1-minute bars, retaining valid distinct timestamps."""

from dh.data.duck import DERIVED_DIR, connect, src

OUT = DERIVED_DIR / "timing_v1"
CACHE = OUT / "windows.parquet"
WINDOWS = (931, 936, 946, 1001, 1031, 1431, 1451)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    if CACHE.exists():
        return
    tmp = CACHE.with_suffix(".tmp")
    with connect(6) as c:
        c.execute("set memory_limit='4GB'")
        c.execute("set preserve_insertion_order=false")
        c.read_parquet(str(DERIVED_DIR / "account_v1" / "signals.parquet")).create_view(
            "sig"
        )
        c.execute(
            f"""create temporary table needed as
        with calendar as (select cal_date, row_number() over(order by cal_date) as i
        from {src('trade_cal')} where exchange='SSE' and is_open=1)
        select distinct ts_code,strftime(strptime(e.cal_date,'%Y%m%d'),'%Y-%m-%d') as dt
        from sig join calendar b on b.cal_date=sig.buy_day
        join calendar e on e.i between b.i and b.i+15"""
        )
        cases = " ".join(f"when hm between {t} and {t+4} then {t}" for t in WINDOWS)
        sql = f"""with m as (
          select ts_code,substr(trade_time,1,10) dt,
          cast(replace(substr(trade_time,12,5),':','') as integer) hm,
          amount,vol,low,high,close
          from {src('stk_mins')} where trade_time>='2025-02-06' and trade_time<'2026-12-26'
          and (ts_code like '60%.SH' or ts_code like '00%.SZ')
          and freq='1min' and amount>0 and vol>0),
        w as (select m.*,case {cases} end as win from m semi join needed using(ts_code,dt))
        select ts_code,replace(dt,'-','') as day,win,sum(amount)/sum(vol) as vwap,
        min(low) as lo,max(high) as hi,count(*) as n,count(distinct hm) as minutes,
        arg_max(close,hm) as last_px,sum(amount) as turnover
        from w where win is not null group by 1,2,3"""
        c.execute(
            f"copy ({sql}) to '{tmp.as_posix()}' (format parquet, compression zstd)"
        )
    tmp.replace(CACHE)


if __name__ == "__main__":
    build()
