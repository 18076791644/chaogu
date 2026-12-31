"""Daily limits, continuity and morning observations from a fixed raw manifest."""

from pathlib import Path
import sys
import duckdb

ROOT = Path("../audit_free/leg1_dragon_v1")
DATA = Path("E:/tigerboard_data")
TRAIN = "20221010"
CUT = "20250630"
DEV = "20250701"
LOCK = "20251231"
TEST = "20260105"
END = "20261225"


def conn():
    c = duckdb.connect()
    c.execute(
        "set threads=12;set memory_limit='8GB';pragma disable_progress_bar;set preserve_insertion_order=false"
    )
    return c


def daily(c, end):
    for k in ("daily", "stk_limit", "trade_cal", "stock_st"):
        c.read_parquet(str(DATA / "clean" / (k + ".parquet"))).create_view(k)
    c.execute(
        f"""create temp table cal as select cal_date dt,pretrade_date prev,row_number() over(order by cal_date) i
 from trade_cal where exchange='SZSE' and is_open=1 and cal_date between '20220701' and '{end}'"""
    )
    c.execute(
        """create temp table h as with a as (
 select d.ts_code,dt,prev,i,d.open,d.close,d.low,d.high,d.pre_close,d.amount*1000 cash,d.vol*100 units,
 l.up_limit,l.down_limit,st.trade_date is not null is_st,d.close=l.up_limit and st.trade_date is null sealed,
 d.high=l.up_limit and st.trade_date is null touched,
 d.low=l.up_limit oneprice,
 exp(sum(ln(d.close/d.pre_close)) over(partition by d.ts_code order by dt))/d.close adj
 from daily d join cal on dt=d.trade_date join stk_limit l using(ts_code,trade_date)
 left join (select distinct ts_code,trade_date from stock_st) st using(ts_code,trade_date)
 where (d.ts_code like '60%.SH' or d.ts_code like '00%.SZ') and d.close>0 and d.pre_close>0),
 b as (select *, i-row_number() over(partition by ts_code,sealed order by i) grp from a)
 select * exclude(grp),case when sealed then row_number() over(partition by ts_code,sealed,grp order by i) else 0 end height
 from b"""
    )


def extract(stage):
    if stage == "test":
        from dragon_dev import verify

        verify()
    if stage == "train":
        ROOT.mkdir()
        files = sorted(
            p.as_posix() for p in (DATA / "parquet/stk_mins").glob("*/*.parquet")
        )
        (ROOT / "files.txt").write_text("\n".join(files))
    else:
        files = (ROOT / "files.txt").read_text().splitlines()
    start, end, last = {
        "train": ("20220930", CUT, "202507"),
        "dev": (DEV, LOCK, "202601"),
        "test": (TEST, END, "202612"),
    }[stage]
    folder = ROOT / stage
    folder.mkdir()
    with conn() as c:
        daily(c, end)
        c.execute(
            "copy (select * from h where dt>=? order by dt,ts_code) to ? (format parquet)",
            [start, str(folder / "daily.parquet")],
        )
        c.execute(
            "copy (select * from cal where dt>=? order by dt) to ? (format parquet)",
            [start, str(folder / "cal.parquet")],
        )
        c.execute(
            "create temp table wanted as select ts_code,dt,up_limit from h where sealed"
        )
        for ym in sorted({f.split("/")[-2] for f in files}):
            if not start[:6] <= ym <= last:
                continue
            fs = [f for f in files if f.split("/")[-2] == ym]
            c.read_parquet(fs).create_view("ticks", replace=True)
            c.execute(
                f"""create or replace temp table s as select ts_code,replace(left(trade_time,10),'-','') dt,
    substr(trade_time,12,5) tm,high,low,close,amount,vol
    from ticks where freq='1min' and (ts_code like '00%.SZ' or ts_code like '60%.SH')
    and left(trade_time,10) between '{start[:4]}-{start[4:6]}-{start[6:]}' and '{end[:4]}-{end[4:6]}-{end[6:]}'"""
            )
            for key, query in [
                (
                    "am",
                    """select ts_code,dt,substr(tm,4)::int t,high,low,close,amount,vol from s where tm between '09:31' and '09:42'""",
                ),
                ("path", "select * from s join wanted using(ts_code,dt)"),
                (
                    "counts",
                    "select ts_code,dt,count(*) n,min(tm) t0,max(tm) t1 from s group by 1,2",
                ),
            ]:
                c.execute(
                    "copy (" + query + ") to ? (format parquet)",
                    [str(folder / f"{key}{ym}.parquet")],
                )
            print(ym, flush=True)


if __name__ == "__main__":
    extract(sys.argv[1])
