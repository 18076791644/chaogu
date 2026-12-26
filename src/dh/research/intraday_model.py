"""Two prespecified execution windows. Predict returns conditional on a hypothetical fill."""

import pandas as pd
import lightgbm as lgb
from dh.research.walk_account import FEATURES
from dh.research.timing import inputs, evaluate, BASE, CACHE, OUT
from dh.data.duck import connect, src
from dh.sim.account import outcome


def features(cutoff):
    old = pd.read_parquet(BASE / "signals.parquet")[
        ["ts_code", "trade_date", "buy_day", *FEATURES]
    ]
    with connect(3) as c:
        c.read_parquet(str(CACHE)).create_view("w")
        recent = c.execute(
            f"""select w.ts_code,w.day buy_day, w.last_px/d.pre_close-1 as gain,
             w.last_px/w.vwap-1 as strength,(w.hi-w.lo)/d.pre_close as amplitude,
             w.last_px/w0.vwap-1 as from_open, w.turnover as recent_value
             from w join w w0 using(ts_code,day)
             join {src('daily')} d on d.ts_code=w.ts_code and d.trade_date=w.day
             where w.win=? and w0.win=931 and w.n=5 and w.minutes=5 and w0.n=5 and w0.minutes=5
             and d.pre_close>0 and w.vwap>0 and w0.vwap>0 and w.lo>0
             and w.vwap between w.lo-.005 and w.hi+.005
             and w0.vwap between w0.lo-.005 and w0.hi+.005""",
            [cutoff],
        ).fetch_df()
    return (
        old.merge(recent, on=["ts_code", "buy_day"], validate="1:1")
        .sort_values(["buy_day", "ts_code"])
        .reset_index(drop=True)
    )


def fit(days, markets, cutoff, entry):
    if cutoff not in (931, 1431) or (cutoff, entry) not in [(931, 936), (1431, 1451)]:
        raise ValueError("observation must finish before entry")
    df = features(cutoff)
    idx = {d: i for i, d in enumerate(days)}
    df["label"], df["known"] = zip(
        *(
            outcome(
                r.ts_code,
                idx[r.buy_day] - 1,
                days,
                markets[entry],
                exit_market=markets[931],
                max_days=15,
            )
            for r in df.itertuples()
        )
    )
    cols = FEATURES + ["gain", "strength", "amplitude", "from_open", "recent_value"]
    df["pred"] = float("nan")
    for month, sub in df[df.buy_day >= "20260101"].groupby(df.buy_day.str[:6]):
        train = df[
            (df.buy_day < month + "01")
            & df.known.notna()
            & (df.known.fillna("") < month + "01")
        ]
        assert len(train) > 500 and train.known.max() < sub.buy_day.min()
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
        model.fit(train[cols], train.label)
        df.loc[sub.index, "pred"] = model.predict(sub[cols])
        df.loc[sub.index, "last_train_exit"] = train.known.max()
    df.to_parquet(OUT / f"research_{entry}.parquet", index=False)
    # Eligibility never depends on future fills or labels.
    ranked = df[df.pred > 0].sort_values(["pred", "ts_code"], ascending=[False, True])
    return ranked.groupby("buy_day").ts_code.apply(lambda x: list(x.iloc[:5])).to_dict()


def run():
    days, _, m = inputs(full=True)
    interval = [d for d in days if d >= "20260101"]
    rows = []
    for cutoff, entry in [(931, 936), (1431, 1451)]:
        picks = fit(days, m, cutoff, entry)
        for hold in (False, True):
            for capital in (10000, 20000, 50000, 100000):
                name = f"fit_{entry}_{int(hold)}_{capital}"
                result = evaluate(interval, picks, m, (entry, 931, hold), name, capital)
                rows.append(
                    dict(cutoff=cutoff, signals=sum(map(len, picks.values())), **result)
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "intraday.csv", index=False)
    print(table[table.capital == 50000].to_string(index=False))


if __name__ == "__main__":
    run()
