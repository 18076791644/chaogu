"""Frozen main-board file list, path proxy and early training bars."""

import sys
from pathlib import Path
from dh.free_v4.path import summarize
from dh.free_v3.model import STATE, DEV, END, db
from low_coverage import OUT


def extract(stage):
    check = stage == "test"
    if check:
        from low_book import verify

        verify()
    root = OUT / stage
    root.mkdir()
    start, end = ("20251231", END) if check else ("20240102", DEV)
    files = (OUT / "snapshot.txt").read_text().splitlines()
    with db() as c:
        c.execute("set threads=9")
        c.read_parquet(str(STATE / "raw.parquet")).create_view("daily")
        c.execute(
            f"""create temp table wanted as select ts_code,dt,up_limit from daily where dt between '{start}' and '{end}' and close=up_limit and not is_st"""
        )
        for ym in sorted(set(f.split("/")[-2] for f in files)):
            if not (("202601" <= ym) if check else ("202401" <= ym <= "202601")):
                continue
            fs = [f for f in files if f.split("/")[-2] == ym]
            c.read_parquet(fs).create_view("q", replace=True)
            c.execute(
                f"""create or replace temp table s as select ts_code,replace(left(trade_time,10),'-','') dt,substr(trade_time,12,5) tm,high,low,close,amount,vol
             from q where freq='1min' and (ts_code like '00%.SZ' or ts_code like '60%.SH')
             and replace(left(trade_time,10),'-','') between '{start}' and '{end}'"""
            )
            c.execute(
                "copy (select * from s join wanted using(ts_code,dt)) to ? (format parquet)",
                [str(root / f"path{ym}.parquet")],
            )
            if not check and ym <= "202409":
                c.execute(
                    """copy (select ts_code,dt,(substr(tm,1,2)::int-9)*60+substr(tm,4)::int minute_no,high,low,close,amount,vol from s where dt<'20240801' and tm between '09:31' and '10:05') to ? (format parquet)""",
                    [str(root / f"early{ym}.parquet")],
                )
            print(ym, flush=True)
        c.read_parquet(str(root / "path*.parquet")).create_view("ticks")
        x = summarize(c, end)
        print(len(x))
        x.to_parquet(root / "summary.parquet", index=False)


if __name__ == "__main__":
    extract(sys.argv[1])
