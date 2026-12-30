"""Point-in-time fits. Training labels are defined here and cannot be supplied by prior research."""

from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import lightgbm as lgb
import duckdb
from .panel import FEATURES, TIMES

CUTS = [
    "20250701",
    "20251001",
    "20260101",
    "20260401",
    "20260701",
    "20261001",
    "20270101",
]


def execution(f, buy, slow=False):
    tag = "slow_" if slow else ""
    lo, hi, vol, vwap = (f[tag + k] for k in ("lo", "hi", "vol", "vwap"))
    slip = 0.003 if slow else 0.001
    size = np.floor(vol.fillna(0) * (0.001 if slow else 0.005) / 100) * 100
    valid = (size > 0) & lo.gt(0) & hi.ge(lo) & vwap.between(lo - 0.005, hi + 0.005)
    if buy:
        cap = np.minimum((f.up_px * 100).round() - 1, np.floor(f.px * 101 + 1e-7))
        valid &= (hi * 100).round().le(cap)
        cents = np.minimum(cap, np.ceil(vwap * 100 * (1 + slip) - 1e-8))
    else:
        cap = np.maximum((f.down_px * 100).round() + 1, np.ceil(f.px * 99 - 1e-7))
        valid &= (lo * 100).round().ge(cap)
        cents = np.maximum(cap, np.floor(vwap * 100 * (1 - slip) + 1e-8))
    return (cents / 100).where(valid, 0.0), size.where(valid, 0.0)


def labels(f):
    price, _ = execution(f, True)
    # 12,500 yuan target order, including minimum commissions, transfer fee and sell tax.
    gross = f.proceeds / price.replace(0, np.nan)
    net = np.log(gross).clip(-0.22, 0.22) - 0.00135
    return dict(
        edge=net.fillna(0),
        downside=net.clip(upper=0).pow(2).fillna(0),
        hold=np.log(f.proceeds / f.px).clip(-0.22, 0.22),
    )


def predict(frame, models):
    return {key: m.predict(frame[FEATURES], num_threads=5) for key, m in models.items()}


def run(out):
    root = out / "fit"
    root.mkdir(exist_ok=True)
    with duckdb.connect() as c:
        c.execute("set threads=5;set memory_limit='6GB'")
        c.read_parquet([str(out / f"panel{t}.parquet") for t in TIMES]).create_view("x")
        c.read_parquet(str(out / "marks.parquet")).create_view("marks")
        c.execute(
            """create temp table coverage as
         select x.dt,slot,count(*)/max(n) fraction from x join
         (select dt,count(*) n from marks group by dt) using(dt) group by 1,2"""
        )
        cov = c.execute("select * from coverage order by 1,2").df()
        cov.to_csv(root / "coverage.csv", index=False)
        if (
            cov.fraction.min() < 0.95
            or cov.fraction.max() > 1
            or not cov.groupby("dt").size().eq(len(TIMES)).all()
        ):
            raise ValueError("quote coverage")
        cut_id = dict(
            c.execute("select dt,min(day_id) from marks group by dt").fetchall()
        )
        folds = []
        for cut, stop in zip(CUTS, CUTS[1:]):
            cutoff = min(i for d, i in cut_id.items() if d >= cut)
            # Deterministic stock-date sample independent of price/outcome, same inclusion rate for winners and losers.
            tr = c.execute(
                """select * from x where eligible and maturity<? and proceeds>0 and dt<?
              and hash(ts_code,dt,slot)%8=0 order by dt,slot,ts_code""",
                [cutoff, cut],
            ).df()
            if not ((tr.day_id < tr.maturity) & (tr.maturity < cutoff)).all():
                raise ValueError("future label")
            test = c.execute(
                "select * exclude(proceeds,maturity) from x where dt>=? and dt<? order by dt,slot,ts_code",
                [cut, stop],
            ).df()
            models = {}
            for name, y in labels(tr).items():
                reg = lgb.LGBMRegressor(
                    learning_rate=0.055,
                    num_leaves=15,
                    n_estimators=70,
                    min_child_samples=350,
                    reg_lambda=8,
                    random_state=2024,
                    deterministic=True,
                    force_col_wise=True,
                    n_jobs=5,
                    verbosity=-1,
                )
                reg.fit(tr[FEATURES], y)
                models[name] = reg.booster_
                models[name].save_model(str(root / f"{cut}_{name}.txt"))
            pred = predict(test, models)
            a = test[["dt", "ts_code", "slot", "px", "eligible"]].assign(**pred)
            for side in ("buy", "sell"):
                for slow in (False, True):
                    k = side + ("_stress" if slow else "")
                    a[k], a[k + "_qty"] = execution(test, side == "buy", slow)
            a.to_parquet(root / f"scores_{cut}.parquet", index=False)
            folds.append(
                dict(
                    cut=cut,
                    n=len(tr),
                    first=tr.dt.min(),
                    last_label=max(
                        d for d, i in cut_id.items() if i <= tr.maturity.max()
                    ),
                    test=len(test),
                )
            )
            (root / "folds.json").write_text(json.dumps(folds, indent=2))
            print(folds[-1], flush=True)
            del test, tr, a, pred


if __name__ == "__main__":
    run(Path(sys.argv[1]))
