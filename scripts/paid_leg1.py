"""Paid diagnostics only. Reconstruct labels from archived bars, never export features to free training."""

from pathlib import Path
import pandas as pd
import numpy as np
from dh.free_hold import account as ac
from dh.sim.account import outcome
from dh.research import four_models as fm
from dh.research.portfolio import leaders

R = Path("../audit_free")
import sys

D = R / ("leg1_r1/hybrid" if "hybrid" in sys.argv else "leg1_r1/paid")
F = R / "autopsy/full"
S = R / "bridge/state"
K = ["ts_code", "dt"]
CAL = pd.read_parquet(S / "cal.parquet")
days = CAL.dt.tolist()
idx = {d: i for i, d in enumerate(days)}


def windows(x):
    return pd.DataFrame(
        [
            (r.ts_code, d)
            for r in x.itertuples()
            for d in days[idx[r.dt] : idx[r.dt] + 16]
        ],
        columns=K,
    ).drop_duplicates()


def data():
    x = pd.read_parquet(R / "autopsy/cached/first.parquet")
    w = windows(x)
    with ac.db() as c:
        c.register("w", w)
        for k in ["history", "snap"]:
            c.read_parquet(str(S / (k + ".parquet"))).create_view(k)
        rows = c.execute(
            """select ts_code,dt,h.close,adj_factor,h.up_limit,h.down_limit,vw36,lo36,hi36,n36,cash35/vol35,lo35,hi35,n35
        from w join history h using(ts_code,dt) join snap using(ts_code,dt)
        join 'E:/tigerboard_data/clean/adj_factor.parquet' using(ts_code) where dt=trade_date"""
        ).fetchall()
    buy = {(s, d): ac.Bar(*v[:8]) for s, d, *v in rows}
    sell = {(s, d): ac.Bar(*v[:4], *v[8:]) for s, d, *v in rows}
    x["label"], x["known"] = zip(
        *(
            outcome(r.ts_code, idx[r.dt] - 1, days, buy, exit_market=sell, max_days=15)
            for r in x.itertuples()
        )
    )
    assert x.label.count() == 18761
    x["from_open"] = x.strength
    return x


def train(hybrid=False):
    D.mkdir()
    x = data()
    ref = pd.read_parquet(F / "scored.parquet").set_index(K)
    logs = []
    experiments = dict(
        full=[],
        time=["first_time_min"],
        opens=["open_times"],
        seal_cash=["fd_ratio"],
        chips=["winner_rate", "chip_conc"],
        static=["auc_ratio"],
        path=["first_time_min", "open_times", "fd_ratio"],
        all6=[
            "first_time_min",
            "open_times",
            "fd_ratio",
            "winner_rate",
            "chip_conc",
            "auc_ratio",
        ],
    )
    if hybrid:
        proxy = pd.read_parquet(R / "leg1_r1/validation/path.parquet")
        costs = pd.read_parquet(R / "route_b/chips.parquet").rename(
            columns={"dt": "prev"}
        )
        x = x.merge(CAL[["dt", "prev"]], on="dt", validate="m:1")
        for table in [proxy, costs]:
            x = x.merge(table, on=["ts_code", "prev"], how="left", validate="m:1")
        original = x.copy()
        swaps = dict(
            minute_time={"first_time_min": "first_touch"},
            minute_opens={"open_times": "reopen"},
            minute_both={"first_time_min": "first_touch", "open_times": "reopen"},
            minute_full={
                "first_time_min": "first_touch",
                "open_times": "reopen",
                "fd_ratio": "locked_share",
            },
            self_chips={
                "winner_rate": "free_winner_rate",
                "chip_conc": "free_chip_conc",
            },
        )
        swaps["six_proxy"] = {
            **swaps["minute_full"],
            **swaps["self_chips"],
            "auc_ratio": "opening_share",
        }
        swaps["no_static_minute"] = swaps["minute_both"]
        experiments = {
            name: (["auc_ratio"] if name == "no_static_minute" else [])
            for name in swaps
        }
    for name, drop in experiments.items():
        if hybrid:
            x = original.copy()
            for col, proxy_col in swaps[name].items():
                x[col] = x[proxy_col]
        folder = D / name
        folder.mkdir()
        folds = []
        for head, known in dict(
            label="known", seal="dt", **{"break": "dt"}, premium="next_day"
        ).items():
            cols = (
                fm.FEATURES
                + ["gain", "strength", "amplitude", "from_open", "recent_value"]
                if head == "label"
                else fm.ENTRY
            )
            fm.train(
                x,
                head,
                [k for k in cols if k not in drop],
                known,
                folds,
                start="20250701",
                out=folder,
            )
        logs.extend(dict(case=name, **f) for f in folds)
        z = x.loc[
            x.dt >= "20250701",
            K
            + [
                "gain",
                "p_label",
                "p_seal",
                "p_break",
                "p_premium",
                "ref_seal",
                "ref_break",
            ],
        ].rename(columns={"p_label": "p_prior"})
        if name == "full":
            for k in ["p_prior", "p_seal", "p_break", "p_premium"]:
                a = z.set_index(K)[k].reindex(ref.index)
                b = ref["prior_score" if k == "p_prior" else k]
                print(
                    k,
                    len(a),
                    np.max(abs(a - b)),
                    (abs(a - b) > 1e-10).sum(),
                    flush=True,
                )
        z.to_parquet(folder / "scores.parquet", index=False)
        print(name, flush=True)
    pd.DataFrame(logs).to_csv(D / "folds.csv", index=False)


if __name__ == "__main__":
    import sys

    if "train" in sys.argv:
        train("hybrid" in sys.argv)


def replay():
    sessions = [d for d in days if d >= "20250701"]
    plans = {}
    extra = pd.read_csv(F / "extra.csv", dtype={"dt": str})
    for folder in D.iterdir():
        if not folder.is_dir():
            continue
        a = pd.read_parquet(folder / "scores.parquet")
        passed = a[
            (a.p_prior > 0)
            & (a.p_seal > a.ref_seal)
            & (a.p_break < a.ref_break)
            & (a.p_premium > 0)
        ]
        top = (
            passed.sort_values(
                ["dt", "p_prior", "ts_code"], ascending=[True, False, True]
            )
            .groupby("dt")
            .head(5)
        )
        first = top[top.gain >= 0.07 - 1e-10][K].assign(decision=0)
        plans[folder.name] = pd.concat([first, extra]).drop_duplicates(K)
    w = windows(pd.concat(plans.values()).drop_duplicates(K))
    with ac.db() as c:
        c.register("w", w)
        c.read_parquet(str(S / "history.parquet")).create_view("h")
        c.read_parquet(
            [str(S / (k + ".parquet")) for k in ["bars", "execution66"]]
        ).create_view("bars")
        paths = {}
        for r in (
            c.execute("select * from bars semi join w using(ts_code,dt)")
            .df()
            .itertuples()
        ):
            paths.setdefault((r.ts_code, r.dt), {})[r.minute_no] = r
        q = c.execute(
            """with s as (select ts_code,dt,close,up_limit,down_limit,adj_factor,close*adj_factor px from h join 'E:/tigerboard_data/clean/adj_factor.parquet' using(ts_code) where dt=trade_date),
        t as (select *,px<avg(px) over(partition by ts_code order by dt rows between 4 preceding and current row) low5 from s)
        select * from t semi join w using(ts_code,dt)"""
        ).df()
        pool = c.execute(
            """select trade_date,ts_code,industry,limit_times,first_time,fd_amount,float_mv from 'E:/tigerboard_data/clean/limit_list_d.parquet' where "limit"='U' and trade_date between '20250205' and '20261225'"""
        ).df()
    market = {
        (r.ts_code, r.dt): ac.Bar(
            r.close, r.adj_factor, r.up_limit, r.down_limit, 0, 0, 0, 0
        )
        for r in q.itertuples()
    }
    below = set(zip(q.ts_code[q.low5], q.dt[q.low5]))
    roles = {(r.ts_code, r.decision): r.role for r in leaders(pool, days).itertuples()}
    heights = {
        (r.ts_code, r.trade_date): r.limit_times
        for r in pool.itertuples()
        if r.ts_code.startswith(("00", "60"))
    }
    flags = (
        pd.read_csv(R / "bridge/moods.csv", dtype={"dt": str})
        .set_index("dt")
        .rename(columns={"old_risk": "risk", "old_breadth": "breadth"})
    )
    exits = {
        (r.ts_code, r.decision): r.score
        for r in pd.read_parquet(F / "exit/exit.parquet")
        .dropna(subset=["score"])
        .itertuples()
    }
    results = []
    for name, p in plans.items():
        for stress in [False, True]:
            case = "stress" if stress else "normal"
            info, v, t = ac.simulate(
                sessions,
                market,
                paths,
                p,
                flags,
                heights,
                roles,
                below,
                exits,
                stress=stress,
            )
            print(name, case, info["ret"], info["pnl1"], info["buy1"])
            assert not info["stale"] and not info["open_end"] and t.held.max() < 15
            if name == "full":
                ref = pd.read_csv(F / f"hold_{case}_nav.csv")
                np.testing.assert_allclose(v.equity, ref.equity, rtol=0, atol=1e-6)
                old = pd.read_csv(
                    F / f"hold_{case}_orders.csv", dtype={"entry": str, "day": str}
                )
                cols = ["day", "code", "entry", "side", "qty", "fee", "pnl", "status"]
                pd.testing.assert_frame_equal(t[cols], old[cols], check_dtype=False)
            results.append(dict(removed=name, case=case, **info))
            t.to_csv(D / name / (case + ".csv"), index=False)
    pd.DataFrame(results).to_csv(D / "results.csv", index=False)


if __name__ == "__main__" and "replay" in sys.argv:
    replay()
