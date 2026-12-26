"""An earlier, previously examined period. Retrain the prior score too."""

import pandas as pd
from dh.research.four_models import (
    OUT,
    ENTRY,
    EXIT,
    inputs,
    train,
    selections,
    run_accounts,
    PRIOR,
    START,
)
from dh.research.walk_account import FEATURES
import lightgbm as lgb


def run():
    begin = "20250701"
    folder = OUT / "2025H2"
    folder.mkdir(exist_ok=True)
    days, _, m = inputs(full=True)
    df = pd.read_parquet(PRIOR / "research_936.parquet")
    df = df[df.buy_day < START].copy()
    df["pred"] = float("nan")
    cols = FEATURES + ["gain", "strength", "amplitude", "from_open", "recent_value"]
    folds = []
    for month, sub in df[df.buy_day >= begin].groupby(df.buy_day.str[:6]):
        cut = month + "01"
        tr = df[(df.buy_day < cut) & df.known.notna() & (df.known.fillna("") < cut)]
        model = lgb.LGBMRegressor(
            n_estimators=80,
            learning_rate=0.04,
            num_leaves=12,
            min_child_samples=100,
            reg_lambda=5,
            random_state=42,
            n_jobs=3,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model.fit(tr[cols], tr.label)
        df.loc[sub.index, "pred"] = model.predict(sub[cols])
        folds.append(
            dict(
                target="prior",
                month=month,
                train=len(tr),
                last_label=tr.known.max(),
                first_pred=sub.buy_day.min(),
                test=len(sub),
            )
        )
    x = pd.read_parquet(OUT / "entry_eval.parquet")
    x = (
        x[x.dt < START]
        .drop(columns=["prior_score"])
        .merge(
            df[["ts_code", "buy_day", "pred"]],
            on=["ts_code", "buy_day"],
            validate="1:1",
        )
        .rename(columns={"pred": "prior_score"})
    )
    z = pd.read_parquet(OUT / "exit_eval.parquet")
    z = z[z.dt < START].copy()
    for target, known in [
        ("seal", "dt"),
        ("break", "dt"),
        ("premium", "next_day"),
        ("delay", "after"),
    ]:
        train(
            z if target == "delay" else x,
            target,
            EXIT if target == "delay" else ENTRY,
            known,
            folds,
            start=begin,
            out=folder,
        )
    pd.DataFrame(folds).to_csv(folder / "folds.csv", index=False)
    hold = {(r.ts_code, r.dt): r.p_delay > 0 for r in z[z.dt >= begin].itertuples()}
    res = run_accounts(
        [d for d in days if begin <= d < START], m, selections(x, begin), hold, folder
    )
    print(
        res.query("capital==50000")[
            ["plan", "exit", "closed", "ret", "dd", "win", "open_end", "top3"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
