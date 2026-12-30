from pathlib import Path
import duckdb, sys

ROOT = Path("E:/tigerboard_data")


def db():
    c = duckdb.connect()
    c.execute(
        "set threads=5;set memory_limit='6GB';set preserve_insertion_order=false;pragma disable_progress_bar"
    )
    return c


def raw(c, k):
    if (
        k
        not in "daily stk_limit stock_st stock_basic daily_basic index_daily trade_cal limit_list_d stk_mins".split()
    ):
        raise ValueError(k)
    p = (
        ROOT / "parquet/stk_mins/**/*.parquet"
        if k == "stk_mins"
        else ROOT / "clean" / (k + ".parquet")
    )
    c.read_parquet(str(p), hive_partitioning=False).create_view(k)


def extract(out):
    out.mkdir(exist_ok=True, parents=True)
    with db() as c:
        raw(c, "stk_mins")
        c.execute(
            """copy (select ts_code,replace(left(trade_time,10),'-','') dt,
  (substr(trade_time,12,2)::int-9)*60+substr(trade_time,15,2)::int minute_no,
  high,low,close,amount,vol from stk_mins where freq='1min' and trade_time>='2024-08-01'
  and trade_time<'2026-12-26' and substr(trade_time,12,5) between '09:31' and '10:05'
  and (ts_code like '60%.SH' or ts_code like '00%.SZ')) to ? (format parquet,compression zstd)""",
            [str(out / "bars.parquet")],
        )


def extra_bar(out):
    # Stress shifts the final execution minute to 10:06, never a signal input.
    with db() as c:
        raw(c, "stk_mins")
        c.execute(
            """copy (select ts_code,replace(left(trade_time,10),'-','') dt,66 minute_no,high,low,close,amount,vol
  from stk_mins where freq='1min' and trade_time>='2025-07-01' and trade_time<'2026-12-26'
  and substr(trade_time,12,5)='10:06' and (ts_code like '60%.SH' or ts_code like '00%.SZ'))
  to ? (format parquet)""",
            [str(out / "execution66.parquet")],
        )


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
