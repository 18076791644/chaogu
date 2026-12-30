"""Second experiment: within-session rankings with strictly past top-K calibration."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import duckdb
import lightgbm as lgb
from .panel import FEATURES, TIMES
from .fit import CUTS, execution
from .account import run as evaluate

COLS = FEATURES + [
    "range_now",
    "loc_now",
    "pull",
    "vwap_dist",
    "cash_now",
    "intensity",
    "volume_change",
    "price_level",
    "market_share",
]


def prepare(out, work):
    with duckdb.connect() as c:
        c.execute(
            "set threads=5;set memory_limit='7GB';set preserve_insertion_order=false"
        )
        c.read_parquet(str(out / "cumulative.parquet")).create_view("cum")
        for t, n in zip(TIMES, (5, 30, 210, 230)):
            c.execute(
                f"""copy (with m as (
                select ts_code,dt,high{t} peak,low{t} floor_px,vol{t} volume,amount{t} cash,
                avg(amount{t}) over w avg_cash,avg(vol{t}) over w avg_volume
                from cum where t{t}={n} and amount{t}>0 and vol{t}>0
                window w as (partition by ts_code order by dt rows between 10 preceding and 1 preceding))
                select p.*, (peak-floor_px)/px range_now,(px-floor_px)/nullif(peak-floor_px,0) loc_now,
                px/peak-1 pull,px*volume/cash-1 vwap_dist,ln(cash) cash_now,cash/avg_cash intensity,
                volume/avg_volume volume_change,ln(px) price_level,cash/sum(cash) over(partition by dt) market_share
                from '{(out/f'panel{t}.parquet').as_posix()}' p left join m using(ts_code,dt)
                order by dt,ts_code) to '{(work/f'data{t}.parquet').as_posix()}' (format parquet,compression zstd)"""
            )
            print("joined", t, flush=True)


def calibrate(hist, cutoff):
    if not hist:
        return {}
    x = pd.concat(hist)
    x = x[x.maturity.lt(cutoff) & x.result.notna()]
    means = {}
    for t, g in x.groupby("slot"):
        # Average over sessions first. Shrink thin histories toward zero.
        daily = g.groupby("dt").result.mean()
        means[t] = float(daily.sum() / (len(daily) + 30)) if len(daily) >= 30 else 0.0
    return means


def train(out, work):
    folder = work / "fit"
    folder.mkdir(exist_ok=True)
    hist = []
    logs = []
    with duckdb.connect() as c:
        c.execute("set threads=5;set memory_limit='6GB'")
        c.read_parquet(str(work / "data*.parquet")).create_view("x")
        ids = dict(c.execute("select dt,min(day_id) from x group by dt").fetchall())
        cuts = ["20250101", "20250401"] + CUTS
        for cut, end in zip(cuts, cuts[1:]):
            cutoff = min(i for d, i in ids.items() if d >= cut)
            tr = c.execute(
                """select * from x where dt<? and maturity<? and eligible and proceeds>0
                and cash_now is not null and hash(ts_code,dt,slot)%8=0 order by dt,slot,ts_code""",
                [cut, cutoff],
            ).df()
            buy, _ = execution(tr, True)
            tr = tr[buy > 0].copy()
            assert tr.maturity.max() < cutoff
            target = np.log(tr.proceeds / buy.loc[tr.index]).clip(-0.2, 0.2)
            relative = target - target.groupby([tr.dt, tr.slot]).transform("mean")
            test = c.execute(
                "select * from x where dt>=? and dt<? order by dt,slot,ts_code",
                [cut, end],
            ).df()
            test["eligible"] &= test.cash_now.notna()
            z = test[["dt", "ts_code", "slot", "px", "eligible"]].copy()
            for k, y in dict(
                alpha=relative,
                downside=target.clip(upper=0) ** 2,
                hold=np.log(tr.proceeds / tr.px).clip(-0.22, 0.22),
            ).items():
                model = lgb.LGBMRegressor(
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
                model.fit(tr[COLS], y)
                model.booster_.save_model(str(folder / f"{cut}_{k}.txt"))
                z[k] = model.predict(test[COLS])
            for side in ("buy", "sell"):
                for slow in (False, True):
                    k = side + ("_stress" if slow else "")
                    z[k], z[k + "_qty"] = execution(test, side == "buy", slow)
            means = calibrate(hist, cutoff)
            # Preserve ranking, do not buy on a non-positive historical expectation.
            z["edge"] = z.slot.map(means).fillna(0) * (1 + z.alpha.clip(-0.1, 0.1))
            if cut >= CUTS[0]:
                z.to_parquet(folder / f"scores_{cut}.parquet", index=False)
            top = (
                z[z.eligible]
                .sort_values(["alpha", "ts_code"], ascending=[False, True])
                .groupby(["dt", "slot"])
                .head(5)
            )
            idx = top.index
            top = top[["dt", "slot", "ts_code", "alpha", "buy"]].copy()
            top["maturity"] = test.loc[idx, "maturity"]
            # Project typical small order fees; use exact paid fees in the portfolio.
            top["result"] = (
                test.loc[idx, "proceeds"] / top.buy.replace(0, np.nan) - 1 - 0.0025
            ).clip(-0.2, 0.2)
            hist.append(top)
            logs.append(
                dict(
                    cut=cut,
                    train=len(tr),
                    last=int(tr.maturity.max()),
                    boundary=cutoff,
                    means=means,
                )
            )
            print(logs[-1], flush=True)
            del test, tr, z
    pd.concat(hist).to_csv(work / "calibration.csv", index=False)
    (folder / "folds.json").write_text(json.dumps(logs, indent=2))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    work = out / "relative"
    work.mkdir(exist_ok=True)
    if "--reuse" not in sys.argv:
        prepare(out, work)
    train(out, work)
    evaluate(work, marks_root=out)
