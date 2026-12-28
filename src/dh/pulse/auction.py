"""Exchange snapshots. Use the last observation in each 15 second bucket, never interpolate."""

from pathlib import Path
import os
import tempfile
import pandas as pd
from dh.data.duck import DERIVED_DIR, PARQUET_DIR, connect, src

ROOT = DERIVED_DIR / "pulse"
RAW = Path(os.getenv("DH_L2_DIR", PARQUET_DIR.parent / "auction_research"))


def extract(c, files):
    if isinstance(files, pd.DataFrame):
        c.register("ticks", files)
    else:
        c.read_parquet([str(p) for p in files]).create_view("ticks", replace=True)
    return c.execute(
        """with b as (
       select ts_code,cast(date as varchar) dt,time t,bid_px1/10000.0 px,
       least(bid_vol1,ask_vol1) matched_vol,
       (bid_vol2-ask_vol2)/nullif(bid_vol2+ask_vol2+2*least(bid_vol1,ask_vol1),0) pressure,
       price/10000.0 final_px
       from ticks where time between 91500000 and 92506000
       qualify row_number() over(partition by date,ts_code,time//100000,time%100000//15000 order by time desc)=1
    ), a as (
       select dt,ts_code,
       arg_max(px,t) filter(t<92000000 and px>0) p19,
       arg_max(px,t) filter(t<92400000 and px>0) p23,
       arg_max(px,t) filter(t<92500000 and px>0) p24,
       arg_max(matched_vol,t) filter(t<92400000) v23,
       arg_max(matched_vol,t) filter(t<92500000) v24,
       max(matched_vol) filter(t<92000000) peak19,
       arg_min(matched_vol,t) filter(t>=92000000 and t<92100000) v20,
       avg(pressure) filter(t>=92400000 and t<92500000) imbalance,
       count(*) filter(t>=92400000 and t<92500000 and px>0) tail_bins,
       count(*) filter(t<92500000 and px>0) bins,
       arg_max(final_px,t) filter(t>=92500000 and final_px>0) opening,
       max(t) final_time
       from b group by 1,2)
       select *,opening/p19-1 lift,opening/p23-1 rush,
       ln((1+v24)/(1+v23)) expansion,greatest(0,1-v20/nullif(peak19,0)) fade
       from a"""
    ).df()


def build():
    dest = ROOT / "auction"
    dest.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.glob("????????.parquet"))
    if not files:
        raise FileNotFoundError(str(RAW))
    with connect(4) as c, tempfile.TemporaryDirectory(dir=dest) as tmp:
        for month in sorted({p.stem[:6] for p in files}):
            group = [p for p in files if p.stem.startswith(month)]
            path = dest / (month + ".parquet")
            if path.exists() and path.stat().st_mtime > max(
                [Path(__file__).stat().st_mtime] + [p.stat().st_mtime for p in group]
            ):
                continue
            df = extract(c, group)
            if set(df.dt) != {p.stem for p in group}:
                raise ValueError("L2 file date mismatch")
            df.to_parquet(Path(tmp) / path.name, index=False, compression="zstd")
            (Path(tmp) / path.name).replace(path)
        c.read_parquet(str(dest / "*.parquet")).create_view("auctions")
        out = c.execute(
            f"""select dt,right(a.ts_code,2) exchange,count(*) stocks,count(opening) as "matched",
        count(*) filter(where bins>=12 and tail_bins>=2) density_ok,
        count(o.open) comparable,count(*) filter(where abs(opening-o.open)>.005) mismatch
        from auctions a left join {src("stk_auction_o")} o on a.dt=o.trade_date and a.ts_code=o.ts_code and a.opening>0 and o.open>0
        group by 1,2 order by 1,2"""
        ).df()
        out = (
            out.set_index(["dt", "exchange"])
            .reindex(
                pd.MultiIndex.from_product(
                    [[p.stem for p in files], ["SH", "SZ"]], names=["dt", "exchange"]
                ),
                fill_value=0,
            )
            .reset_index()
        )
        out.to_csv(ROOT / "audit.csv", index=False)
        print(out.groupby("exchange").sum(numeric_only=True))
        print("missing exchange", out[out.stocks.eq(0)].to_dict("records"))


if __name__ == "__main__":
    build()
