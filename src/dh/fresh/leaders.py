"""Conditional payoff and tail probability on intraday leaders."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import duckdb
import lightgbm as lgb
from .relative import COLS
from .fit import CUTS, execution
from .account import run as evaluate


def train(out, work):
    folder = work / "fit"
    folder.mkdir(exist_ok=True)

    logs = []
    with duckdb.connect() as c:
        c.execute("set threads=5;set memory_limit='6GB'")
        c.read_parquet(str(out / "relative" / "data*.parquet")).create_view("x")
        ids = dict(c.execute("select dt,min(day_id) from x group by dt").fetchall())
        cuts = CUTS
        for cut, end in zip(cuts, cuts[1:]):
            cutoff = min(i for d, i in ids.items() if d >= cut)
            tr = c.execute(
                """select * from x where dt<? and maturity<? and eligible and proceeds>0
                and cash_now is not null and gain>=.02 order by dt,slot,ts_code""",
                [cut, cutoff],
            ).df()
            buy, _ = execution(tr, True)
            tr = tr[buy > 0].copy()
            assert tr.maturity.max() < cutoff
            target = (tr.proceeds / buy.loc[tr.index] - 1).clip(-0.2, 0.2)
            tail = target > 0.05
            test = c.execute(
                "select * from x where dt>=? and dt<? order by dt,slot,ts_code",
                [cut, end],
            ).df()
            test["eligible"] &= test.cash_now.notna() & test.gain.ge(0.02)
            z = test[["dt", "ts_code", "slot", "px", "eligible"]].copy()
            for k, y in dict(
                prob=tail,
                up=target[tail],
                rest=target[~tail],
                downside=target.clip(upper=0) ** 2,
                hold=np.log(tr.proceeds / tr.px).clip(-0.22, 0.22),
            ).items():
                model = (lgb.LGBMClassifier if k == "prob" else lgb.LGBMRegressor)(
                    n_estimators=75,
                    learning_rate=0.06,
                    num_leaves=15,
                    min_child_samples=300,
                    reg_lambda=8,
                    random_state=2024,
                    deterministic=True,
                    force_col_wise=True,
                    n_jobs=5,
                    verbosity=-1,
                )
                model.fit(tr.loc[y.index, COLS], y)
                model.booster_.save_model(str(folder / f"{cut}_{k}.txt"))
                z[k] = model.booster_.predict(test[COLS])
            for side in ("buy", "sell"):
                for slow in (False, True):
                    k = side + ("_stress" if slow else "")
                    z[k], z[k + "_qty"] = execution(test, side == "buy", slow)
            z["edge"] = z.prob * z.up + (1 - z.prob) * z.rest - 0.0025
            z.to_parquet(folder / f"scores_{cut}.parquet", index=False)
            logs.append(
                dict(
                    cut=cut,
                    train=len(tr),
                    tail=int(tail.sum()),
                    last=int(tr.maturity.max()),
                    boundary=cutoff,
                )
            )
            print(logs[-1], flush=True)
            del test, tr, z

    (folder / "folds.json").write_text(json.dumps(logs, indent=2))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    work = out / "leaders"
    work.mkdir(exist_ok=True)

    train(out, work)
    evaluate(work, marks_root=out, diagnostic=False)
