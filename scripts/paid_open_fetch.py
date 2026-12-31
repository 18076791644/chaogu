"""Independent member download. Do not alter the free data tree."""

import os, time, threading, concurrent.futures as cf
from pathlib import Path
import pandas as pd
import tushare as ts

ROOT = Path("../audit_paid/dragon_v2_ablation")
RAW = ROOT / "auction"
local = threading.local()
gate = threading.Lock()


def fetch(d):
    dest = RAW / f"{d}.parquet"
    if dest.exists():
        return
    if not hasattr(local, "api"):
        local.api = ts.pro_api(os.environ["DATAAPI_TOKEN"], timeout=20)
        local.api._DataApi__http_url = "https://data.000666.site/dataapi"
    for i in range(4):
        try:
            with gate:
                time.sleep(0.52)
            x = local.api.stk_auction(trade_date=d)
            if x.empty:
                print("empty", d, flush=True)
                return
            assert (
                x.trade_date.eq(d).all()
                and x.ts_code.is_unique
                and 3000 < len(x) < 10000
            )
            tmp = dest.with_suffix(".tmp")
            x.to_parquet(tmp, index=False, compression="zstd")
            tmp.replace(dest)
            return
        except Exception as e:
            print(d, type(e).__name__, flush=True)
            time.sleep(2**i)
    raise ValueError(d)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    x = pd.read_parquet("E:/tigerboard_data/clean/trade_cal.parquet")
    days = sorted(
        x.loc[
            (x.exchange == "SSE")
            & (x.is_open == 1)
            & x.cal_date.between("20250101", "20261225"),
            "cal_date",
        ]
    )
    with cf.ThreadPoolExecutor(10) as ex:
        for i, _ in enumerate(ex.map(fetch, ["20261230", "20261231"] + days)):
            if i % 50 == 0:
                print(i, len(days), flush=True)
