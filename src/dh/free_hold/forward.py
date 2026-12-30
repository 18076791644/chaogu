"""Public quote checks only. Do not mix these rows into model training."""

from pathlib import Path
import sys
import pandas as pd
from dh.live.quotes import parse_tencent, fetch_batch_tencent
from dh.live.free_daily import fetch_limit_pools, EM_UT
from .fit import pool_rows


def check(out):
    folder = out / "forward"
    folder.mkdir(exist_ok=True)
    cols = "ts_code source close prev_close volume amount_yuan avg_price limit_up limit_down high low turnover float_mv quote_time".split()
    x = pd.read_parquet(
        out / "raw.parquet",
        filters=[("dt", "=", "20261225")],
        columns=["ts_code", "close"],
    )
    report = []
    for p in sorted(folder.glob("20*.parquet")):
        z = pd.read_parquet(p, columns=cols)
        if (
            set(z.source) != {"tencent"}
            or not z.quote_time.str.startswith(p.stem).all()
        ):
            raise ValueError("provider/date")
        z = z[z.ts_code.str.startswith(("60", "00"))]
        y = (
            x[["ts_code", "close"]]
            .rename(columns={"close": "prior"})
            .merge(z, on="ts_code", validate="1:1")
        )
        ratio = y.amount_yuan / (y.volume * 100)
        report.append(
            dict(
                day=p.stem,
                rows=len(z),
                joint=len(y),
                close_matches=(abs(y.prev_close - y.prior) < 0.005).sum(),
                within_range=ratio.between(y.low - 0.005, y.high + 0.005).sum(),
                missing=z[cols].isna().any(axis=1).sum(),
            )
        )
        x = z
    print(pd.DataFrame(report))
    pd.DataFrame(report).to_csv(folder / "continuity.csv", index=False)
    sample = parse_tencent(fetch_batch_tencent(["sh000001", "sz000001", "sh600000"]))
    pd.DataFrame(sample).rename(columns={"price": "close"})[cols].to_csv(
        folder / "spot.csv", index=False
    )
    if not EM_UT:
        print("Pool comparison blocked: DH_EM_UT is not set")
        return
    hist = pool_rows()
    stats = []
    for day in ["20261223", "20261224", "20261225"]:
        live = fetch_limit_pools(day)
        live = live[(live["limit"] == "U") & live.ts_code.str.startswith(("60", "00"))]
        joint = hist[hist.trade_date == day].merge(
            live, on=KEYS, how="outer", indicator=True, validate="1:1"
        )
        checks = {}
        for k in ["first_time", "open_times", "limit_times", "fd_amount"]:
            left, right = (
                pd.to_numeric(joint[k + s], errors="coerce") for s in ["_x", "_y"]
            )
            checks[k] = int(left.eq(right).sum())
        stats.append(
            dict(
                day=day, union=len(joint), both=joint._merge.eq("both").sum(), **checks
            )
        )
    pd.DataFrame(stats).to_csv(folder / "pool.csv", index=False)


KEYS = ["trade_date", "ts_code", "limit"]
if __name__ == "__main__":
    check(Path(sys.argv[1]))
