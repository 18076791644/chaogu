"""Six predeclared first-board decision rules sharing frozen out-of-fold inputs."""

import sys, json
from pathlib import Path
import lightgbm as lgb
import pandas as pd
import numpy as np
from dh.free_v3.model import KEY, COST, START, DEV, END, fields, read
from dh.free_v3.replay import assemble, simulate, digest
from dh.free_hold.account import plans
from dh.free_v2.portfolio import veto
from .prior import BASE, panel
from .ablation import concentration
from .thresholds import SOURCE, largest
from .rank import variant

CONTROL = BASE.parent / "leg1_r6_final"
NAMES = ["V6"] + ["V7" + c for c in "ABCDEF"]
RAW = fields(False)["prior"] + COST
META = [
    "p_prior",
    "p_premium",
    "seal_edge",
    "safe_edge",
    "relative",
    "gain",
    "breadth",
    "rel_turn",
]


def signals(x):
    x = x.copy()
    x["seal_edge"] = x.p_seal - x.ref_seal
    x["safe_edge"] = x.ref_break - x.p_break
    cols = ["p_prior", "p_seal", "safe_edge", "p_premium", "uniform", "gain"]
    group = x.groupby("dt")
    n = group.dt.transform("size")
    ranks = (group[cols].rank() - 0.5).div(n, axis=0)
    x["relative"] = ranks.uniform
    x["A"] = ranks.mean(axis=1)
    x["B"] = ranks.median(axis=1)
    x["C"] = (
        np.tanh(x.p_prior / 0.03)
        + np.tanh(x.p_premium / 0.01)
        + np.tanh(x.seal_edge / 0.15)
        + np.tanh(x.safe_edge / 0.1)
        + 2 * x.relative
        - 1
        + np.tanh(x.gain / 0.05)
    ) / 6
    x["F"] = x.A
    x["half"] = variant(x.assign(p_prior=1.0), x.uniform, True, False).p_prior.gt(0)
    return x


def training(x, cut):
    return x[
        (x.dt < cut)
        & (x.known.fillna("99999999") < cut)
        & (x.seen.fillna("99999999") < cut)
        & x.net.notna()
        & x.stress_net.notna()
    ]


def fit(dest, end):
    stage = dest.name
    src = SOURCE / stage
    read("context", end, START, root=src).to_parquet(
        dest / "context.parquet", index=False
    )
    base = read("Day5_chips/scores", end, root=BASE.parent / "leg1_r3" / stage)
    z = panel(BASE / stage, end)
    extra = list(
        dict.fromkeys([c for c in RAW + ["breadth", "rel_turn"] if c not in base])
    )
    x = base
    for t in [
        read("rank", end, root=src)[KEY + ["uniform"]],
        z[KEY + extra],
        pd.read_parquet(dest / "labels.parquet"),
    ]:
        x = x.merge(t, on=KEY, validate="1:1")
    assert (
        len(x) == len(base) and not x[["uniform", "p_prior", "gain"]].isna().any().any()
    )
    x = signals(x)
    x["D"] = x["E"] = np.nan
    folder = dest / "models"
    folder.mkdir()
    logs = []
    for month, g in x.groupby(x.dt.str[:6]):
        cut = month + "01"
        t = training(x, cut)
        if len(t) < 500 or t.dt.nunique() < 20:
            continue
        for name, cols, y in [
            ("D", RAW, t.net),
            ("E", META, (t.net + t.stress_net) / 2),
        ]:
            model = lgb.LGBMRegressor(
                n_estimators=60,
                num_leaves=8,
                min_child_samples=100,
                reg_lambda=10,
                learning_rate=0.04,
                random_state=42,
                n_jobs=4,
                force_col_wise=True,
                deterministic=True,
                verbosity=-1,
            )
            model.fit(t[cols], y)
            path = folder / f"{month}_{name}.txt"
            model.booster_.save_model(str(path))
            x.loc[g.index, name] = model.booster_.predict(g[cols], num_threads=4)
            logs.append(
                dict(
                    name=name,
                    cut=cut,
                    n=len(t),
                    days=t.dt.nunique(),
                    last=max(t.known.max(), t.seen.max()),
                    mean=y.mean(),
                    sha256=digest(path),
                )
            )
    pd.DataFrame(logs).to_csv(dest / "folds.csv", index=False)
    x[
        KEY
        + [
            "half",
            "p_prior",
            "p_premium",
            "p_seal",
            "ref_seal",
            "p_break",
            "ref_break",
            "gain",
        ]
        + list("ABCDEF")
    ].to_parquet(folder / "scores.parquet", index=False)


def first(a, name):
    c = name[-1]
    warm = a.D.isna()
    v6 = a[
        a.half
        & (a.p_prior > 0.002)
        & (a.p_premium > 0)
        & (a.p_seal > a.ref_seal)
        & (a.p_break < a.ref_break)
    ]

    def top(x, col):
        return (
            x.sort_values(["dt", col, "ts_code"], ascending=[True, False, True])
            .groupby("dt")
            .head(5)
        )

    v6 = top(v6, "p_prior")
    v6 = v6[v6.gain >= 0.075 - 1e-10]
    if name == "V6":
        return v6[KEY]
    if c == "A":
        keep = a.A >= 0.8
    elif c == "B":
        pos = (
            a.sort_values(["dt", "B", "ts_code"], ascending=[True, False, True])
            .groupby("dt")
            .cumcount()
            + 1
        )
        keep = pos.reindex(a.index) <= np.ceil(
            a.groupby("dt").dt.transform("size") * 0.1
        )
    elif c == "C":
        keep = a.C > 0.5
    elif c in ("D", "E"):
        keep = a[c] > 0
    elif c == "F":
        keep = (a.p_prior > 0) & (a.A >= 0.75)
    else:
        raise ValueError(name)
    out = top(a[keep], c)[KEY]
    if c in ("D", "E"):
        out = pd.concat([v6[v6.dt.isin(a.loc[warm, "dt"])][KEY], out])
    return out


def policy(cfg, a, best, b, flags, events, cal, ctx):
    extra = plans(a.iloc[:0], best, b, flags, gain=0.075, industry=True, original=True)
    p = pd.concat([first(a, cfg[1]).assign(decision=0), extra]).drop_duplicates(KEY)
    p = veto(p, events, cal)
    check = p.merge(ctx[KEY + ["trap"]], on=KEY, how="left", validate="1:1")
    return check.loc[check.decision.eq(0) | ~check.trap.fillna(True), p.columns]


def replay_complete(sessions, args, plan, stress, omit):
    from dh.free_v3.model import db, STATE

    extended = set()
    while True:
        info, v, t = simulate(sessions, plan=plan, stress=stress, omit=omit, **args)
        missing = set(t.loc[t.held >= 15, "code"]) - extended
        if not missing:
            return info, v, t
        with db() as c:
            c.register("codes", pd.DataFrame({"ts_code": sorted(missing)}))
            c.read_parquet(str(STATE / "bars.parquet")).create_view("bars")
            bars = c.execute(
                "select * from bars semi join codes using(ts_code) where dt between ? and ? and minute_no between 31 and 41",
                [START, sessions[-1]],
            ).df()
            for r in bars.itertuples():
                args["paths"].setdefault((r.ts_code, r.dt), {})[r.minute_no] = r
        extended.update(missing)


def audit(dest, end):
    dev = end == DEV
    days, sets, args = assemble(
        dest, end, {k: ("models", k) for k in NAMES}, policy=policy
    )
    ref = CONTROL / "validation/G75P0T0R2"
    if not dev:
        pd.testing.assert_frame_equal(
            sets["V6"].reset_index(drop=True),
            pd.read_parquet(ref / "plan.parquet").reset_index(drop=True),
        )
    start = str(pd.read_csv(dest / "folds.csv").cut.min())
    rows = []
    for name, p in sets.items():
        folder = dest / name
        folder.mkdir()
        p.to_parquet(folder / "plan.parquet", index=False)
        cases = ["normal", "stress", "post", "post_stress"]
        if not dev:
            cases += ["omit5", "same5", "restart2026"]
        for case in cases:
            sessions = [
                d
                for d in days
                if (
                    d >= start
                    if case.startswith("post")
                    else d > DEV if case == "restart2026" else True
                )
            ]
            info, v, t = replay_complete(
                sessions,
                args,
                plan=p,
                stress=case.endswith("stress"),
                omit=own if case == "omit5" else common if case == "same5" else (),
            )
            # Preserve unpriced holdings at their last mark and flag affected scenarios.
            assert info["stale"] == v.stale.sum()
            if info["stale"]:
                print(name, case, "missing marks", info["stale"], flush=True)
            if case == "normal":
                own = largest(t)
                if name == "V6":
                    common = own
            for kind, frame in [("orders", t), ("nav", v)]:
                f = f"{case}_{kind}.csv"
                frame.to_csv(folder / f, index=False)
                if not dev and name == "V6" and not case.startswith("post"):
                    pd.testing.assert_frame_equal(
                        pd.read_csv(folder / f), pd.read_csv(ref / f), check_exact=True
                    )
            rows.append(
                dict(
                    name=name, case=case, start=sessions[0], **info, **concentration(t)
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(dest / "audit.csv", index=False)
    print(
        df[["name", "case", "ret", "dd", "buy1", "pnl1", "open_end"]].to_string(
            index=False
        )
    )


def lock(root):
    dev = root / "dev"
    df = pd.read_csv(dev / "audit.csv")
    x = df[df.case.isin(["post", "post_stress"])].pivot(
        index="name", columns="case", values="ret"
    )
    floor = (x - x.loc["V6"]).min(axis=1)
    return dict(
        cut=DEV,
        versions=NAMES,
        lead=floor.drop("V6").idxmax(),
        delta=floor.drop("V6").max(),
        script=digest(Path(__file__)),
        labels_script=digest(Path(__file__).with_name("v7_labels.py")),
        **{
            k: digest(dev / k)
            for k in ["folds.csv", "audit.csv", "models/scores.parquet"]
        },
    )


def main(root, stage):
    dest = root / stage
    record = root / "lock.json"
    if stage == "dev":
        if record.exists():
            raise FileExistsError(record)
        fit(dest, DEV)
        audit(dest, DEV)
        record.write_text(json.dumps(lock(root), indent=2))
    elif stage == "validation":
        if json.loads(record.read_text()) != lock(root):
            raise ValueError("development changed")
        fit(dest, END)
        x = pd.read_csv(dest / "folds.csv")
        pd.testing.assert_frame_equal(
            x[x.cut < 20260101], pd.read_csv(root / "dev/folds.csv")
        )
        pd.testing.assert_frame_equal(
            read("models/scores", DEV, root=dest).reset_index(drop=True),
            read("models/scores", DEV, root=root / "dev").reset_index(drop=True),
            check_exact=True,
        )
        audit(dest, END)
    else:
        raise ValueError(stage)
    print(record.read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
