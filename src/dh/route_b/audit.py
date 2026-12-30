"""Compare every field on the full composite key, preserving duplicate seats."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import duckdb


def reconcile(out):
    report = []
    for k in ["list", "inst"]:
        key = ["trade_date", "ts_code", "reason"] + (
            ["side", "exalter"] if k == "inst" else []
        )
        sort = key + (["buy", "sell", "net_buy"] if k == "inst" else ["amount"])
        for dt in [
            "20250630",
            "20250701",
            "20260901",
            "20261223",
            "20261224",
            "20261225",
        ]:
            live = pd.read_parquet(out / "em" / f"{k}{dt}.parquet")
            saved = duckdb.sql(
                f"select * from 'E:/tigerboard_data/clean/top_{k}.parquet' where trade_date='{dt}'"
            ).df()
            if list(live.columns) != list(saved.columns) or not len(live):
                raise ValueError("schema or coverage")
            for a in (live, saved):
                a.sort_values(sort, inplace=True)
                a["occ"] = a.groupby(key, dropna=False).cumcount()
            df = live.merge(
                saved, on=key + ["occ"], how="outer", indicator=True, validate="1:1"
            )
            bad = df._merge.ne("both")
            for col in live.columns.drop("occ"):
                delta = 0
                if col in key:
                    err = bad
                else:
                    x, y = df[col + "_x"], df[col + "_y"]
                    if pd.api.types.is_numeric_dtype(x):
                        delta = (x - y).abs().max()
                        diff = (x - y).abs()
                        tol = (
                            0.00500001
                            if col in ["turnover_rate", "net_rate", "amount_rate"]
                            else 1e-6
                        )
                        err = bad | x.isna().ne(y.isna()) | diff.gt(tol)
                    else:
                        err = bad | x.fillna("").ne(y.fillna(""))
                report.append(
                    dict(
                        day=dt,
                        kind=k,
                        field=col,
                        live=len(live),
                        local=len(saved),
                        unmatched=bad.sum(),
                        errors=err.sum(),
                        max_abs=delta,
                    )
                )
    r = pd.DataFrame(report)
    r.to_csv(out / "reconcile.csv", index=False)
    return r


if __name__ == "__main__":
    r = reconcile(Path(sys.argv[1]))
    print(r.groupby(["kind", "field"])[["errors", "max_abs"]].max().to_string())
