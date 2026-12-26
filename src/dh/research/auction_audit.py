"""Read-only checks for both extractors. Missing slots are flags, not evidence of deletion."""

from pathlib import Path
from dh.data.duck import CLEAN_DIR, DERIVED_DIR, connect
import pandas as pd
import argparse, csv


def compare(c, full, partial):
    for view, p in [("orig", full), ("sample", partial)]:
        c.read_parquet(str(p)).create_view(view, replace=True)
    return c.execute(
        """select (select count(*) from orig),(select count(*) from sample),
             (select count(*) from (select * from orig except all select * from sample)),
             (select count(*) from (select * from sample except all select * from orig))"""
    ).fetchall()[0]


def audit(folder, manifest=None):
    files = sorted(folder.glob("[0-9]" * 8 + ".parquet"))
    if not files:
        raise ValueError("没有日期文件")
    planned = {}
    if manifest:
        with manifest.open(encoding="utf-8-sig") as f:
            planned = {d: int(n) for d, n, *_ in list(csv.reader(f))[1:]}
    rows = []
    with connect(3) as c:
        c.read_parquet(str(CLEAN_DIR / "stk_auction_o.parquet")).create_view("opening")
        for p in files:
            c.read_parquet(str(p)).create_view("q", replace=True)
            counts = c.execute(
                """with s as (
                  select ts_code,count(*) n,
                  countif(date!=? or time not between 91500000 and 92509999) invalid,
                  countif(time<92000000) early,
                  countif(time>=92400000 and time<92500000) late,
                  countif(time<92500000 and bid_px1=ask_px1 and bid_px1>0 and bid_vol1>0) valid,
                  countif(time<92500000 and (bid_vol2>0 or ask_vol2>0)) imbalance,
                  arg_min(price,time) filter(where time>=92500000 and price>0)/10000.0 px
                  from q group by ts_code)
             select sum(n),count(*),sum(invalid),countif(early=0),countif(late=0),
              countif(valid=0),sum(imbalance),countif(px>0 and a.open>0),
              countif(px>0 and a.open>0 and abs(px-a.open)<0.001)
             from s left join opening a on a.ts_code=s.ts_code and a.trade_date=?""",
                [int(p.stem), p.stem],
            ).fetchall()[0]
            rows.append([p.stem, planned.get(p.stem), *counts])
    for missing in sorted(set(planned) - {p.stem for p in files}):
        rows.append([missing, planned[missing], 0, 0])
    df = pd.DataFrame(
        rows,
        columns="date expected rows stocks invalid no_early no_late no_match imbalance_rows comparable equal".split(),
    )
    df = df.sort_values("date")
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DERIVED_DIR / "auction_audit.csv", index=False)
    print(df[df.rows > 0].tail(10).to_string(index=False))
    print("unavailable", sum(df.rows == 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--folder", type=Path, default=CLEAN_DIR.parent / "auction_research"
    )
    ap.add_argument("--manifest", type=Path)
    args = ap.parse_args()
    audit(args.folder, args.manifest)
