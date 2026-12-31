"""Only minute data from the frozen V1 manifest. Audit references are separate."""

import sys
from dragon_data import ROOT as V1, conn, LOCK, TEST, END

ROOT = V1.with_name("leg1_dragon_v2")


def extract(test):
    if test:
        from dv2_run import verify

        verify()
    else:
        ROOT.mkdir()
    dest = ROOT / ("test" if test else "dev")
    dest.mkdir()
    a, b = (TEST, END) if test else ("20220920", LOCK)
    files = (V1 / "files.txt").read_text().splitlines()
    with conn() as c:
        for ym in sorted({p.split("/")[-2] for p in files}):
            if not a[:6] <= ym <= ("202612" if test else "202601"):
                continue
            fs = [p for p in files if p.split("/")[-2] == ym]
            c.read_parquet(fs).create_view("ticks", replace=True)
            c.execute(
                """copy (select ts_code,replace(left(trade_time,10),'-','') dt,open,high,low,close,vol,amount
            from ticks where freq='1min' and substr(trade_time,12,5)='09:30'
            and (ts_code like '00%.SZ' or ts_code like '60%.SH') and replace(left(trade_time,10),'-','') between ? and ?) to ? (format parquet)""",
                [a, b, str(dest / f"first{ym}.parquet")],
            )
            print(ym, flush=True)


if __name__ == "__main__":
    extract(sys.argv[1] == "test")
