"""Fit independent monthly and quarterly models, storing each vintage."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
from dh.sim.account import outcome, Bar
from .source import db, raw
from .mood import mood

START = "20250701"
KEY = ["ts_code", "dt"]
CORE = "turnover_ratio float_mv close vol_ratio_5d ret20 gap_open_pct cnt_u_60d is_yizi pct_chg amount gain strength amplitude recent_value".split()
POOL = "first_time_min open_times fd_ratio".split()
EXIT = "day_ret day_gap range_pct close_loc day_value late_return morning_gain opening_gain from_open distance turn swing day_breadth temp temp_chg prem_close breadth ld lu jj_rate_main".split()
BREAK = "decision yesterday gap circ_mv breakout_prev vr surge opening_gain gain distance retreat spread cash_now pressure recent burst turn illiq industry industry_flow strong abnormal relative edge chg advance tight slope".split()


def fields(pool):
    base = (POOL if pool else []) + CORE
    return dict(
        prior=base + ["from_open"],
        **dict.fromkeys(
            ["seal", "break", "premium"],
            base + "dist_limit gap from_open_px rel_turn breadth mean_gain".split(),
        ),
        exit=EXIT,
    )


def pool_rows():
    with db() as c:
        raw(c, "limit_list_d")
        return c.execute(
            """select ts_code,trade_date,"limit",limit_times,open_times,first_time,fd_amount from limit_list_d
  where "limit"='U' and trade_date between '20240101' and '20261225' and (ts_code like '00%.SZ' or ts_code like '60%.SH')"""
        ).df()


def attach(x, pool):
    x = x.copy()
    if pool is not None:
        u = pool.loc[
            pool["limit"] == "U",
            [
                "ts_code",
                "trade_date",
                "limit_times",
                "first_time",
                "open_times",
                "fd_amount",
            ],
        ].rename(columns={"trade_date": "prev"})
        x = x.merge(u, on=["ts_code", "prev"], how="left", validate="m:1")
        t = pd.to_numeric(x.first_time, errors="coerce")
        x["first_time_min"] = (
            t // 10000 * 60 + t // 100 % 100 + t % 100 / 60 - 570
        ).round(2)
        x["fd_ratio"] = x.fd_amount / x.amount.replace(0, np.nan)
        first = x.limit_times.eq(1)
    else:
        first = x.height.eq(1)
    x["day_ret"] = x.pct_chg / 100
    x["day_value"] = x.amount
    x["morning_gain"] = x.gain
    x["opening_gain"] = x.gap
    x["from_open"] = x.from_open_px
    x["distance"] = x.strength
    x["turn"] = x.cash35
    x["swing"] = x.amplitude
    a = x[first].copy()
    a["recent_value"] = a.cash35
    a["from_open"] = a.strength
    a["dist_limit"] = a.up_limit / a.px35 - 1
    a["rel_turn"] = a.cash35 / a.amount.replace(0, np.nan)
    a["breadth"] = a.gain.gt(0).groupby(a.dt).transform("mean")
    a["mean_gain"] = a.groupby("dt").gain.transform("mean")
    return a, x


def labels(a, x, out):
    a["break"] = (1 - a.seal.astype(int)).where(a.day_high >= a.up_limit)
    a["seal"] = a.seal.astype(int)
    x["exit"] = (x.next_vwap * x.next_adj / (x.vw36 * x.adj) - 1).where(
        x.n36.eq(5)
        & x.next_n.eq(5)
        & (x.hi36 > x.down_limit + 0.005)
        & (x.next_hi > x.next_down + 0.005)
        & x.vw36.between(x.lo36 - 0.005, x.hi36 + 0.005)
        & x.next_vwap.between(x.next_lo - 0.005, x.next_hi + 0.005)
    )
    days = pd.read_parquet(out / "cal.parquet").dt.tolist()
    ix = {d: i for i, d in enumerate(days)}
    buy = {
        (r.ts_code, r.dt): Bar(
            r.final_px, r.adj, r.up_limit, r.down_limit, r.vw36, r.lo36, r.hi36, r.n36
        )
        for r in a.itertuples()
    }
    with db() as c:
        for k in ("history", "snap"):
            c.read_parquet(str(out / (k + ".parquet"))).create_view(k)
        need = pd.DataFrame(
            [
                (r.ts_code, d)
                for r in a.itertuples()
                for d in days[ix[r.dt] + 1 : ix[r.dt] + 16]
            ],
            columns=KEY,
        ).drop_duplicates()
        c.register("need", need)
        rows = c.execute(
            "select ts_code,dt,close,adj,up_limit,down_limit,cash35/vol35,lo35,hi35,n35 from need join history using(ts_code,dt) join snap using(ts_code,dt)"
        ).fetchall()
    sell = {(k, d): Bar(*v) for k, d, *v in rows}
    a["prior"], a["known"] = zip(
        *(
            outcome(r.ts_code, ix[r.dt] - 1, days, buy, exit_market=sell, max_days=15)
            for r in a.itertuples()
        )
    )


def fit_model(folder, period, k, tr, cols, y, classification=False):
    args = dict(
        n_estimators=80,
        num_leaves=12,
        min_child_samples=100,
        learning_rate=0.04,
        reg_lambda=5,
        random_state=42,
    )
    if k == "exit":
        args.update(n_estimators=55, num_leaves=8, min_child_samples=75, reg_lambda=10)
    if k in ("fill", "profit", "loss"):
        args = dict(
            n_estimators=65,
            num_leaves=12,
            min_child_samples=150,
            learning_rate=0.05,
            random_state=11,
        )
    model = (lgb.LGBMClassifier if classification else lgb.LGBMRegressor)(
        **args, verbosity=-1, n_jobs=4, deterministic=True, force_col_wise=True
    )
    model.fit(tr[cols], y)
    model.booster_.save_model(str(folder / f"{period}_{k}.txt"))


def score(folder, period, k, g):
    m = lgb.Booster(model_file=str(folder / f"{period}_{k}.txt"))
    return m.predict(g[m.feature_name()], num_threads=4)


def monthly(out, pool):
    folder = out / ("em" if pool is not None else "qq")
    folder.mkdir(exist_ok=True)
    a, x = attach(pd.read_parquet(out / "boards.parquet"), pool)
    mood_frame = mood(out, pool is not None)
    mood_frame.to_parquet(folder / "mood.parquet", index=False)
    x = x.merge(mood_frame.rename(columns={"dt": "prev"}), on="prev", validate="m:1")
    labels(a, x, out)
    logs = []
    for k, cols in fields(pool is not None).items():
        z = x if k == "exit" else a
        known = {"prior": "known", "seal": "dt", "break": "dt"}.get(k, "nxt")
        for month, g in z[z.dt >= START].groupby(z.dt.str[:6]):
            cut = month + "01"
            tr = z[(z.dt < cut) & (z[known].fillna("99999999") < cut) & z[k].notna()]
            assert len(tr) >= 300 and tr[known].max() < g.dt.min()
            fit_model(folder, month, k, tr, cols, tr[k], k in ("seal", "break"))
            z.loc[g.index, "p_" + k] = score(folder, month, k, g)
            z.loc[g.index, "ref_" + k] = tr[k].mean()
            logs.append(
                dict(
                    period=month,
                    head=k,
                    n=len(tr),
                    last=tr[known].max(),
                    cut=cut,
                    ref=tr[k].mean(),
                )
            )
        print(folder, k, len(z), flush=True)
    pd.DataFrame(logs).to_csv(folder / "folds.csv", index=False)
    a[a.dt >= START].to_parquet(folder / "first.parquet", index=False)
    x.loc[x.dt >= START, KEY + ["p_exit"]].to_parquet(
        folder / "exit.parquet", index=False
    )


def quarterly(out, suffix=""):
    folder = out / ("breakout" + suffix)
    folder.mkdir(exist_ok=True)
    data = out / "neutral_data" if suffix else out
    x = pd.concat([pd.read_parquet(data / f"b{t}.parquet") for t in [35, 45, 60]])
    x = x.merge(
        pd.read_parquet(data / "targets.parquet"), on=KEY + ["decision"], validate="1:1"
    ).sort_values(["dt", "decision", "ts_code"])
    x["loss"] = (x.net < -0.02).astype(int)
    x["profit"] = x.net.clip(-0.1, 0.1)
    dates = sorted(x.dt.unique())
    logs = []
    for q, g in x[x.dt >= START].groupby(pd.to_datetime(x.dt).dt.to_period("Q")):
        cut = dates[dates.index(g.dt.min()) - 5]
        train = x[x.known.fillna("99999999") < cut]
        for k in ["fill", "loss", "profit"]:
            tr = train if k == "fill" else train[train.net.notna()]
            assert tr.known.max() < cut
            fit_model(
                folder,
                q,
                k,
                tr,
                BREAK,
                tr["filled" if k == "fill" else k],
                k != "profit",
            )
            x.loc[g.index, "p_" + k] = score(folder, q, k, g)
            logs.append(dict(period=q, head=k, n=len(tr), last=tr.known.max(), cut=cut))
        print(q, len(train), flush=True)
    pd.DataFrame(logs).to_csv(folder / "folds.csv", index=False)
    x[(x.dt >= START) & (x.decision == 60)].to_parquet(
        folder / "ten.parquet", index=False
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    quarterly(out)
    monthly(out, None)
    monthly(out, pool_rows())
