from pathlib import Path
import duckdb

OUT = Path("../audit_free/leg1_low_v1")
DATA = Path("E:/tigerboard_data")


def audit():
    c = duckdb.connect()
    c.execute("set threads=10;set memory_limit='6GB';pragma disable_progress_bar")
    files = sorted((DATA / "parquet/stk_mins").glob("*/*.parquet"))
    (OUT / "snapshot.txt").write_text("\n".join(p.as_posix() for p in files))
    c.execute(
        """create table d as select ts_code,trade_date dt from 'E:/tigerboard_data/clean/daily.parquet'
 where (ts_code like '60%.SH' or ts_code like '00%.SZ') and vol>0"""
    )
    print(
        "daily",
        c.sql("select min(dt),max(dt),count(*) from d").fetchall(),
        len(files),
        flush=True,
    )
    c.execute("create table m(ts_code varchar,dt varchar,n int)")
    for folder in sorted(set(p.parent for p in files)):
        paths = [str(f) for f in files if f.parent == folder]
        c.read_parquet(paths).create_view("t", replace=True)
        c.execute(
            """insert into m select ts_code,replace(left(trade_time,10),'-',''),count(distinct substr(trade_time,12,5))
  from t where freq='1min' and (ts_code like '60%.SH' or ts_code like '00%.SZ') group by 1,2"""
        )
        print(folder.name, len(paths), flush=True)
    c.execute(
        "copy (select ts_code,dt,max(n) n from m group by 1,2) to ? (format parquet)",
        [str(OUT / "minutes.parquet")],
    )
    c.read_parquet(str(OUT / "minutes.parquet")).create_view("u")
    z = c.sql(
        """select left(dt,6) ym,min(dt) first_dt,max(dt) last_dt,count(distinct dt) sessions,count(*) expected,
 count(n) present,countif(n=241) complete,count(*)-countif(n=241) missing from d left join u using(ts_code,dt) group by 1 order by 1"""
    ).df()
    z.to_csv(OUT / "coverage.csv", index=False, lineterminator="\n")
    print(z.tail(12))


if __name__ == "__main__":
    audit()
