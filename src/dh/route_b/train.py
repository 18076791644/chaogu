import sys
from pathlib import Path
import numpy as np
import pandas as pd
from dh.free_hold.fit import fields, score, fit_model, labels, attach, START, KEY
from .chips import CHIPS


def chip_join(frame, chips):
    if not frame.prev.lt(frame.dt).all():
        raise ValueError("invalid as-of date")
    return frame.merge(
        chips.rename(columns={"dt": "prev"}),
        on=["ts_code", "prev"],
        how="left",
        validate="m:1",
    )


def train(out):
    base = out / "base"
    x, s = attach(pd.read_parquet(base / "boards.parquet"), None)
    labels(x, s, base)
    x = chip_join(x, pd.read_parquet(out / "chips.parquet"))
    folder = out / "first"
    folder.mkdir(exist_ok=True)
    logs = []
    for k, cols in fields(False).items():
        if k == "exit":
            continue
        known = {"prior": "known", "seal": "dt", "break": "dt"}.get(k, "nxt")
        for month, g in x[x.dt >= START].groupby(x.dt.str[:6]):
            cut = month + "01"
            tr = x[x.dt.lt(cut) & x[known].fillna("99999999").lt(cut) & x[k].notna()]
            assert len(tr) >= 300 and tr[known].max() < cut <= g.dt.min()
            fit_model(
                folder, month, k, tr, cols + CHIPS[:2], tr[k], k in ("seal", "break")
            )
            x.loc[g.index, "p_" + k] = score(folder, month, k, g)
            x.loc[g.index, "ref_" + k] = tr[k].mean()
            logs.append(
                dict(
                    period=month,
                    head=k,
                    cut=cut,
                    last=tr[known].max(),
                    n=len(tr),
                    ref=tr[k].mean(),
                )
            )
    pd.DataFrame(logs).to_csv(folder / "folds.csv", index=False)
    x[x.dt >= START].to_parquet(folder / "signals.parquet", index=False)


def infer_first(out, x, chips, day):
    folder = out / "first"
    a = chip_join(x, chips)
    refs = pd.read_csv(
        folder / "folds.csv", dtype={"period": str}, float_precision="round_trip"
    )
    for k in ("prior", "seal", "break", "premium"):
        a["ref_" + k] = refs[(refs.period == day[:6]) & (refs["head"] == k)].ref.item()
        a["p_" + k] = score(folder, day[:6], k, a) if len(a) else np.nan
    return a


if __name__ == "__main__":
    train(Path(sys.argv[1]))
