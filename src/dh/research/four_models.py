"""Monthly out-of-time estimates for first-board trades, without auction path data."""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from dh.research.timing import inputs
from dh.research.timing_cache import OUT as PRIOR, CACHE
from dh.research.walk_account import FEATURES
from dh.data.duck import connect, src
from dh.sim.account import price, simulate

OUT = PRIOR.parent / "four_models"
ENTRY = FEATURES + [
    "gain",
    "strength",
    "amplitude",
    "recent_value",
    "dist_limit",
    "gap",
    "from_open_px",
    "rel_turn",
    "breadth",
    "mean_gain",
]
EXIT = [
    "day_ret",
    "day_gap",
    "range_pct",
    "close_loc",
    "day_value",
    "sealed",
    "touch",
    "late_return",
    "day_breadth",
]
TARGETS = ("seal", "break", "premium", "delay")
START = "20260101"


def make_panels(days, m):
    # Frozen comparison model: only use its out-of-time score and pre-entry columns.
    df = pd.read_parquet(
        PRIOR / "research_936.parquet",
        columns=[
            "ts_code",
            "buy_day",
            "pred",
            *FEATURES,
            "gain",
            "strength",
            "amplitude",
            "recent_value",
        ],
    )
    df.rename(columns={"pred": "prior_score"}, inplace=True)
    idx = {d: i for i, d in enumerate(days)}
    keys = pd.DataFrame(
        sorted(
            {
                (r.ts_code, t)
                for r in df[["ts_code", "buy_day"]].itertuples()
                for t in days[idx[r.buy_day] : idx[r.buy_day] + 6]
            }
        ),
        columns=["ts_code", "trade_date"],
    )
    with connect(3) as c:
        c.execute("set memory_limit='1600MB'")
        c.register("needed", keys)
        c.read_parquet(str(CACHE)).create_view("windows")
        day = c.execute(
            f"""select ts_code,trade_date as dt,d.open as opening,d.high,d.low,d.close as final_px,
            d.pre_close,d.amount as day_value,l.up_limit,a.adj_factor
            from needed join {src('daily')} d using(ts_code,trade_date)
            left join {src('stk_limit')} l using(ts_code,trade_date)
            left join {src('adj_factor')} a using(ts_code,trade_date)"""
        ).fetch_df()
        early = c.execute(
            """select ts_code,day as dt,last_px as early_px from windows
          where win=931 and minutes=5 and n=5"""
        ).fetch_df()
    day = day.merge(early, on=["ts_code", "dt"], how="left", validate="1:1")
    day = day[
        (day.pre_close > 0)
        & (day.opening > 0)
        & (day.final_px > 0)
        & (day.up_limit > 0)
    ].copy()
    day["sealed"] = (
        (day.final_px * 100).round().eq((day.up_limit * 100).round()).astype(int)
    )
    day["touch"] = (day.high * 100).round().ge((day.up_limit * 100).round()).astype(int)
    day["day_ret"] = day.final_px / day.pre_close - 1
    day["day_gap"] = day.opening / day.pre_close - 1
    day["range_pct"] = (day.high - day.low) / day.pre_close
    day["close_loc"] = (day.final_px - day.low) / (day.high - day.low).replace(
        0, np.nan
    )
    day["late_return"] = day.final_px / day.early_px - 1
    day["day_breadth"] = day.groupby("dt").day_ret.transform("mean")
    day["next_day"] = day.dt.map(dict(zip(days, days[1:])))
    day["after"] = day.dt.map(dict(zip(days, days[2:])))
    nxt = day[["ts_code", "dt", "opening", "adj_factor"]].rename(
        columns={"dt": "next_day", "opening": "next_open", "adj_factor": "next_factor"}
    )
    day = day.merge(nxt, how="left", on=["ts_code", "next_day"], validate="m:1")
    day["premium"] = (
        day.next_open * day.next_factor / (day.final_px * day.adj_factor) - 1
    )
    df = df.merge(
        day, left_on=["ts_code", "buy_day"], right_on=["ts_code", "dt"], validate="1:1"
    )
    df["dist_limit"] = df.up_limit / df.early_px - 1
    df["gap"] = df.day_gap
    df["from_open_px"] = df.early_px / df.opening - 1
    df["rel_turn"] = df.recent_value / df.amount.replace(0, np.nan)
    df["breadth"] = df.gain.gt(0).groupby(df.dt).transform("mean")
    df["mean_gain"] = df.groupby("dt").gain.transform("mean")
    df["seal"] = df.sealed
    # Conditional probability given a touch at some point in today's session.
    df["break"] = (1 - df.sealed).where(df.touch == 1)

    def sale(code, date):
        bar = m[931].get((code, date))
        px, _ = price(bar, False)
        return px * bar.adj if px else np.nan

    day["delay"] = [
        sale(code, d2) / sale(code, d1) - 1
        for code, d1, d2 in zip(day.ts_code, day.next_day, day.after)
    ]
    return df, day


def train(panel, target, features, known, folds, *, start=START, out=OUT):
    classifier = target in ("seal", "break")
    pred = "p_" + target
    panel[pred] = np.nan
    panel["ref_" + target] = np.nan
    for month, sub in panel[panel.dt >= start].groupby(panel.dt.str[:6]):
        cut = month + "01"
        tr = panel[
            (panel.dt < cut)
            & panel[known].fillna("99999999").lt(cut)
            & panel[target].notna()
        ]
        if len(tr) < 300 or tr[known].max() >= sub.dt.min():
            raise ValueError("insufficient training data or overlapping labels")
        cls = lgb.LGBMClassifier if classifier else lgb.LGBMRegressor
        model = cls(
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
        model.fit(tr[features], tr[target])
        panel.loc[sub.index, pred] = (
            model.predict_proba(sub[features])[:, 1]
            if classifier
            else model.predict(sub[features])
        )
        panel.loc[sub.index, "ref_" + target] = tr[target].mean()
        folds.append(
            dict(
                target=target,
                month=month,
                train=len(tr),
                last_label=tr[known].max(),
                first_pred=sub.dt.min(),
                test=len(sub),
            )
        )
    model.booster_.save_model(str(out / (target + "_last_fold.txt")))
    test = panel.loc[panel.dt.ge(start) & panel[target].notna() & panel[pred].notna()]
    y = test[target]
    p = test[pred]
    ref = test["ref_" + target]
    return dict(
        target=target,
        n=len(test),
        actual=y.mean(),
        prediction=p.mean(),
        auc=roc_auc_score(y, p) if classifier else np.nan,
        rank_ic=y.corr(p, method="spearman") if not classifier else np.nan,
        mse=((y - p) ** 2).mean(),
        reference_mse=((y - ref) ** 2).mean(),
    )


def selections(entry, start=START):
    # Reject candidates by information available by 09:35 only.
    x = entry[entry.dt >= start][
        [
            "ts_code",
            "dt",
            "prior_score",
            "p_seal",
            "p_break",
            "p_premium",
            "ref_seal",
            "ref_break",
        ]
    ].copy()
    x["quality"] = x.p_seal * (1 - x.p_break)
    gates = (x.p_seal > x.ref_seal) & (x.p_break < x.ref_break) & (x.p_premium > 0)

    def top(mask, col):
        return (
            x[mask]
            .sort_values([col, "ts_code"], ascending=[False, True])
            .groupby("dt")
            .ts_code.apply(lambda r: list(r.iloc[:5]))
            .to_dict()
        )

    return {
        "prior": top(x.prior_score > 0, "prior_score"),
        "three": top(gates, "quality"),
        "combined": top(gates & (x.prior_score > 0), "prior_score"),
    }


def run_accounts(interval, m, plans, hold_map, out=OUT):
    rows = []
    for name, picks in plans.items():
        for method in ["next", "sealed", "dynamic"]:
            for cash in [10000, 20000, 50000, 100000]:
                nav, trades = simulate(
                    interval,
                    m[936],
                    picks,
                    cash,
                    exit_market=m[931],
                    hold_sealed=method == "sealed",
                    hold_decisions=hold_map if method == "dynamic" else None,
                )
                v = pd.DataFrame(nav)
                t = pd.DataFrame(
                    trades,
                    columns=[
                        "day",
                        "code",
                        "side",
                        "status",
                        "held",
                        "entry",
                        "px",
                        "qty",
                        "fee",
                        "pnl",
                        "cash",
                    ],
                )
                if t.held.max() >= 15:
                    raise ValueError("holding period outside cache")
                sales = t[t.status == "sell"]
                k = f"{name}_{method}_{cash}"
                t.to_csv(out / (k + "_orders.csv"), index=False)
                v.to_csv(out / (k + "_nav.csv"), index=False)
                rows.append(
                    dict(
                        plan=name,
                        exit=method,
                        capital=cash,
                        signals=sum(map(len, picks.values())),
                        buys=(t.status == "buy").sum(),
                        closed=len(sales),
                        win=(sales.pnl > 0).mean(),
                        ret=v.equity.iloc[-1] / cash - 1,
                        final=v.equity.iloc[-1],
                        dd=v.drawdown.min(),
                        avg_exposure=(1 - v.cash / v.equity).mean(),
                        fees=t.fee.sum(),
                        delayed=(sales.held > 1).sum(),
                        blocked=(t.status == "locked_up").sum(),
                        open_end=v.positions.iloc[-1],
                        stale=v.stale.sum(),
                        top3=sales.pnl.nlargest(3).sum(),
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(out / "accounts.csv", index=False)
    return result


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    days, _, m = inputs(full=True)
    entry, close = make_panels(days, m)
    folds = []
    metrics = []
    for target, known in [
        ("seal", "dt"),
        ("break", "dt"),
        ("premium", "next_day"),
        ("delay", "after"),
    ]:
        metrics.append(
            train(
                close if target == "delay" else entry,
                target,
                EXIT if target == "delay" else ENTRY,
                known,
                folds,
            )
        )
    pd.DataFrame(folds).to_csv(OUT / "folds.csv", index=False)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    print(metrics.to_string(index=False))
    entry.to_parquet(OUT / "entry_eval.parquet", index=False)
    close.to_parquet(OUT / "exit_eval.parquet", index=False)
    hold = {
        (r.ts_code, r.dt): r.p_delay > 0 for r in close[close.dt >= START].itertuples()
    }
    interval = [d for d in days if d >= START]
    res = run_accounts(interval, m, selections(entry), hold)
    print(res[res.capital == 50000].to_string(index=False))


if __name__ == "__main__":
    run()
