"""Four fixed low-entry alternatives. Precommit the decision before evaluation."""

from pathlib import Path
import hashlib, json, sys, re
import pandas as pd
import numpy as np
import lightgbm as lgb
from low_engine import Engine, START, DEV, END, KEY, OUT
from leg2_placebo import compare

NAMES = ["book_rule", "book_strict", "low_ridge", "low_lgb"]
BANDS = [(0.005, 0.045), (0.01, 0.055), (0.015, 0.065)]
TIMES = [34, 35, 36]
SEED = 20261231
MIN = 10
FEATURES = "heat early locked_share bounce support small free_support_5 gap gain reopen".split()
FILES = [
    "low_coverage",
    "low_extract",
    "low_panel",
    "low_engine",
    "low_book",
    "low_accept",
]
RULES = dict(
    min_each=MIN,
    choice="solo max min ret; tie by declared order; no eligible = diagnostic only",
    primary="09:35 1%-5.5% top one",
    clocks=[32, 35, 45],
    alpha=100,
    seed=SEED,
    n=500,
    A="full and restart, solo positive both, both orders >=no1 stress and both return/dd",
    B="full both modes fills>=20 sealed <=5%, omit3 and omit5 profitable solo, positive restart",
    C="full solo at least 7 of 9 both positive, median stress >= half baseline stress and >0",
    D="one sided matched signal day p<=.05 both costs full",
)


def scan():
    deny = r"(?i)(?:[/\\]derived|cyq_|moneyflow|kpl_|limit_cpt_list|ths_hot|dc_hot|margin|fina_indicator|income\.parquet|balancesheet|cashflow|forecast\.parquet|stk_alert|stk_high_shock|share_float|auction|adj_factor|index_member_all|limit_list_d|leg1_r[1-9]|G75P|hf_[a-z]+|[Ll]2\.parquet)"
    hashes = {}
    for name in FILES:
        p = Path(__file__).with_name(name + ".py")
        s = p.read_text(encoding="utf-8-sig")
        assert not re.search(
            deny,
            "\n".join(
                line
                for line in s.splitlines()
                if not line.strip().startswith("deny =")
                and not line.strip().startswith("deny=")
            ),
        ), name
        hashes[name] = hashlib.sha256(s.encode()).hexdigest()
    for name in [
        "dev.csv",
        "timing_dev.csv",
        "coverage.csv",
        "snapshot.txt",
        "dev/summary.parquet",
        "dev/p35.parquet",
        "dev/p45.parquet",
        "dev/p32.parquet",
        "dev/score.csv",
    ]:
        hashes[name] = hashlib.sha256((OUT / name).read_bytes()).hexdigest()
    return hashes


def verify():
    record = json.loads((OUT / "lock.json").read_text())
    assert record["hashes"] == scan() and record["rules"] == RULES
    return record


def candidates(test, t, band=BANDS[1], strict=False):
    frames = [
        pd.read_parquet(OUT / k / f"p{t}.parquet")
        for k in (["test"] if t in (34, 36) else ["dev", "test"] if test else ["dev"])
    ]
    x = pd.concat(frames, ignore_index=True)
    assert test or x.dt.max() <= DEV
    x = x[
        x.gain.between(band[0] - 1e-10, band[1] + 1e-10) & ~x.bad & ~x.trap.fillna(True)
    ].copy()
    if strict:
        x = x[x.breakout & (x.vr > 1.2) & (x.vr < 4.6) & (x.float_mv < 1e10)]
        if t == 45:
            x = x[
                (x.gap >= -0.03)
                & (x.gap < 0)
                & (x.minred > x.pre_close)
                & (x.edge45 >= -1e-9)
            ]
        else:
            x = x[x.gap >= 0.01 - 1e-10]
    x = x.copy()
    x["early"] = 1 - x.first_touch / 60
    x["small"] = -np.log(x.float_mv.clip(lower=1))
    x["heat"] = x.heat.fillna(0.5)
    ranks = x.groupby("dt")[FEATURES].rank(pct=True).fillna(0.5)
    x["book"] = (
        x.heat
        + (ranks.early + ranks.locked_share) / 2
        + (ranks.bounce + ranks.support) / 2
        + (ranks.small + ranks.free_support_5) / 2
    ) / 4
    return x.reset_index(drop=True)


def panels(test):
    z = {(35, 1): candidates(test, 35)}
    if test:
        for t in TIMES:
            for j, b in enumerate(BANDS):
                if (t, j) != (35, 1):
                    z[t, j] = candidates(test, t, b)
    else:
        for t in [32, 45]:
            z[t, 1] = candidates(False, t)
    for t in [34, 35, 36, 45] if test else [35, 45]:
        z[t, "strict"] = candidates(test, t, strict=True)
    return z


def mature(train, cut):
    return train[
        (train.dt < cut) & (train.settled.fillna("99999999") < cut) & train.y.notna()
    ]


def train_models(engine, base, test, root, names):
    z = base.copy()
    z["y"], z["settled"] = zip(*(engine.label(r) for r in z.itertuples()))
    z[KEY + ["y", "settled"]].to_csv(root / "labels.csv", index=False)
    models = {}
    logs = []
    for cut in ["20250701", "20251001"] + (
        ["20260101", "20260401", "20260701", "20261001"] if test else []
    ):
        a = mature(z, cut)
        assert a.settled.max() < cut and len(a) >= 30
        med = a[FEATURES].median().fillna(0)
        v = a[FEATURES].fillna(med)
        mean = v.mean()
        scale = v.std(ddof=0).replace(0, 1)
        X = ((v - mean) / scale).to_numpy()
        y = a.y.to_numpy()
        ridge = tree = None
        if "low_ridge" in names:
            ridge = np.linalg.solve(
                X.T @ X + 100 * np.eye(X.shape[1]), X.T @ (y - y.mean())
            )
        if "low_lgb" in names:
            tree = lgb.LGBMRegressor(
                n_estimators=40,
                learning_rate=0.05,
                max_depth=2,
                num_leaves=4,
                min_child_samples=30,
                reg_lambda=20,
                random_state=SEED,
                n_jobs=2,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
            tree.fit(X, y)
            tree.booster_.save_model(str(root / f"tree{cut}.txt"))
        logs.append(
            dict(
                cut=cut,
                n=len(a),
                first=a.dt.min(),
                latest=a.settled.max(),
                mean=y.mean(),
                ridge=str(ridge),
            )
        )
        models[cut] = (med, mean, scale, y.mean(), ridge, tree)
    pd.DataFrame(logs).to_csv(root / "folds.csv", index=False)
    return models


def score(x, models):
    x = x[x.dt >= START].copy()
    x["book_rule"] = x["book_strict"] = x.book
    for cut, (med, mu, scale, avg, w, tree) in models.items():
        end = (pd.Timestamp(cut) + pd.DateOffset(months=3)).strftime("%Y%m%d")
        g = x[x.dt.between(cut, end, inclusive="left")]
        if g.empty:
            continue
        X = ((g[FEATURES].fillna(med) - mu) / scale).to_numpy()
        if w is not None:
            z = pd.Series(avg + X @ w, index=g.index)
            x.loc[g.index, "low_ridge"] = 0.8 * g.book + 0.2 * z.groupby(g.dt).rank(
                pct=True
            )
        if tree is not None:
            x.loc[g.index, "low_lgb"] = tree.booster_.predict(X, num_threads=2)
    return x


def choose_pool(z, models, name, t=35, j=1):
    if name == "book_strict":
        early = z[t, "strict"]
        if j != 1:
            early = candidates(True, t, BANDS[j], True)
        late = z[45, "strict"] if j == 1 else candidates(True, 45, BANDS[j], True)
        x = pd.concat([early, late[~late.dt.isin(early.dt)]]).reset_index(drop=True)
    else:
        x = z[t, j]
    g = score(x, models)
    ranked = g[g.low_lgb > 0] if name == "low_lgb" and "low_lgb" in g else g
    plan = ranked.sort_values(
        ["dt", name, "ts_code"], ascending=[True, False, True]
    ).drop_duplicates("dt")
    return plan, g[g.dt.isin(plan.dt)].sort_values(["dt", "ts_code"]).reset_index(
        drop=True
    )


def select_winner(df):
    a = df.pivot(index="name", columns="stress", values="ret").min(axis=1)
    fills = df.groupby("name").fills.min()
    eligible = [n for n in NAMES if fills[n] >= MIN]
    return max(eligible or NAMES, key=lambda n: a[n]), bool(eligible)


def setup(test, names):
    root = OUT / ("test" if test else "dev")
    z = panels(test)
    pool = pd.concat(list(z.values()), ignore_index=True)
    if test:
        pool = pd.concat(
            [pool] + [candidates(True, 45, b, True) for b in BANDS], ignore_index=True
        )
    engine = Engine(END if test else DEV, pool)
    models = (
        train_models(engine, z[35, 1], test, root, names)
        if set(names) & {"low_ridge", "low_lgb"}
        else {}
    )
    return z, engine, models


def dev():
    assert not (OUT / "lock.json").exists()
    z, e, m = setup(False, NAMES)
    rows = []
    times = []
    plans = []
    for name, t in [(n, 35) for n in NAMES] + [("book_rule", 32), ("book_rule", 45)]:
        p, g = choose_pool(z, m, name, t)
        plans.append(
            p[KEY + ["minute", name]].rename(columns={name: "score"}).assign(name=name)
        )
        print(name, t, len(p), len(g), flush=True)
        for stress in [False, True]:
            info, o, _ = e.run(list(p.itertuples()), stress)
            pd.DataFrame(o).to_csv(
                OUT / "dev" / f"{name}_{t}_{int(stress)}.csv", index=False
            )
            row = dict(
                name=name,
                minute=t,
                stress=stress,
                pool=len(g),
                late=int((p.minute == 45).sum()),
                **info,
            )
            if t == 35:
                rows.append(row)
            if name == "book_rule":
                times.append(row)
    pd.concat(plans).to_csv(OUT / "dev/score.csv", index=False)
    for k, x in [("dev", rows), ("timing_dev", times)]:
        df = pd.DataFrame(x)
        df.to_csv(OUT / (k + ".csv"), index=False, lineterminator="\n")
        print(
            df[
                ["name", "minute", "stress", "pool", "signals", "fills", "ret", "dd"]
            ].to_string(index=False)
        )
    return select_winner(pd.DataFrame(rows))


def lock():
    winner, eligible = select_winner(pd.read_csv(OUT / "dev.csv"))
    with (OUT / "lock.json").open("x") as f:
        json.dump(
            dict(winner=winner, eligible=eligible, cut=DEV, rules=RULES, hashes=scan()),
            f,
            indent=2,
        )
    print(winner, eligible)


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        dev()
    elif sys.argv[1] == "lock":
        lock()
