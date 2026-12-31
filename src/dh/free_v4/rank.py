"""Round 5. Daily LambdaRank with separate order and admission experiments."""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from dh.free_v3.model import KEY, START, DEV, END, COST, fields, read
from dh.free_v3.replay import digest, run
from .prior import BASE, CFG, panel, mature
from .ablation import develop, concentration
from .heads import aligned

MODES = ("uniform", "recent")
BINS = [-0.05, 0, 0.05, 0.10]


def training(z, cut):
    t = mature(z, "day5", cut).sort_values(KEY[::-1]).copy()
    t["grade"] = np.digitize(t.y_day5, BINS)
    t = t[t.groupby("dt").grade.transform("nunique") > 1].copy()
    t["age"] = t.dt.nunique() - t.dt.rank(method="dense")
    return t


def evaluate(x, mode):
    values = []
    for _, g in x.dropna(subset=["y_day5"]).groupby("dt"):
        if len(g) < 5:
            continue
        y = np.digitize(g.y_day5, BINS)
        if y.min() == y.max():
            continue
        gains = 2**y - 1
        w = 1 / np.log2(np.arange(2, 7))
        order = np.lexsort((g.ts_code.to_numpy(), -g[mode].to_numpy()))[:5]
        values.append(
            (
                gains[order] @ w / (np.sort(gains)[::-1][:5] @ w),
                g.y_day5.iloc[order].mean(),
            )
        )
    a = np.asarray(values)
    return dict(mode=mode, days=len(a), ndcg5=a[:, 0].mean(), top5_mean=a[:, 1].mean())


def fit(dest, end, modes):
    src = BASE.parent / "leg1_r3" / dest.name
    read("context", end, START, root=src).to_parquet(
        dest / "context.parquet", index=False
    )
    base = read("Day5_chips/scores", end, root=src).reset_index(drop=True)
    x = panel(BASE / dest.name, end)
    folder = dest / "models"
    folder.mkdir()
    logs = []
    cols = fields(False)["prior"] + COST
    for month, g in x[x.dt >= START].groupby(x.dt.str[:6]):
        cut = month + "01"
        t = training(x, cut)
        groups = t.groupby("dt", sort=False).size().to_numpy()
        assert len(t) >= 300 and t.date_day5.max() < cut
        for mode in modes:
            model = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=80,
                num_leaves=12,
                learning_rate=0.04,
                min_child_samples=100,
                reg_lambda=5,
                random_state=42,
                n_jobs=4,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
                lambdarank_truncation_level=8,
            )
            weight = None if mode == "uniform" else np.exp2(-t.age / 60)
            model.fit(t[cols], t.grade, group=groups, sample_weight=weight)
            path = folder / f"{month}_{mode}.txt"
            model.booster_.save_model(str(path))
            x.loc[g.index, mode] = model.booster_.predict(g[cols], num_threads=4)
            logs.append(
                dict(
                    mode=mode,
                    cut=cut,
                    n=len(t),
                    groups=len(groups),
                    last=t.date_day5.max(),
                    sha256=digest(path),
                )
            )
    pd.DataFrame(logs).to_csv(dest / "folds.csv", index=False)
    obs = x[x.dt >= START]
    pred = aligned(base, obs[KEY + list(modes)])
    pred.to_parquet(dest / "rank.parquet", index=False)
    data = pred.assign(day5=base.p_prior).merge(
        obs[KEY + ["y_day5"]], on=KEY, validate="1:1"
    )
    metrics = pd.DataFrame(
        [
            dict(period=period, **evaluate(g, m))
            for period, g in data.groupby(np.where(data.dt <= DEV, "dev", "2026"))
            for m in ["day5", *modes]
        ]
    )
    metrics.to_csv(dest / "quality.csv", index=False)
    print(metrics.to_string(index=False))
    return base, pred


def variant(base, s, half=False, reorder=True):
    # Transport the original gate through the existing replay API; scores are ordinal only.
    order = (
        base[KEY]
        .assign(value=s)
        .sort_values(["dt", "value", "ts_code"], ascending=[True, False, True])
    )
    pos = (order.groupby("dt").cumcount() + 1).reindex(base.index)
    n = base.groupby("dt").dt.transform("size")
    keep = base.p_prior.gt(0.002)
    if half:
        keep &= pos.le((n + 1) // 2)
    return base.assign(
        p_prior=((n + 1 - pos) if reorder else base.p_prior).where(keep, 0.0)
    )


def prepare(dest, base, pred, modes):
    variants = {"Day5": base, "day_half": variant(base, base.p_prior, True, False)}
    for m in modes:
        variants[m + "_order"] = variant(base, pred[m])
        variants[m + "_gate"] = variant(base, pred[m], True, False)
        variants[m + "_both"] = variant(base, pred[m], True)
    configs = {}
    for name, a in variants.items():
        folder = dest / ("scores_" + name)
        folder.mkdir()
        a.to_parquet(folder / "scores.parquet", index=False)
        configs[name] = (folder.name, *CFG)
    return configs


def lock(dev):
    q = pd.read_csv(dev / "quality.csv")
    winner = (
        q[q["mode"].isin(MODES) & q.period.eq("dev")]
        .sort_values(["ndcg5", "top5_mean"], ascending=False)
        .iloc[0]["mode"]
    )
    return dict(
        cut=DEV,
        winner=winner,
        script=digest(Path(__file__)),
        **{k: digest(dev / (k + ".csv")) for k in ("quality", "audit", "folds")},
    )


def main(root, stage):
    dest = root / stage
    record = root / "lock.json"
    if stage == "dev":
        root.mkdir()
        modes = MODES
    elif stage == "validation":
        data = lock(root / "dev")
        if data != json.loads(record.read_text()):
            raise ValueError("lock mismatch")
        modes = [data["winner"]]
    else:
        raise ValueError(stage)
    dest.mkdir()
    base, pred = fit(dest, DEV if stage == "dev" else END, modes)
    configs = prepare(dest, base, pred, modes)
    if stage == "dev":
        df = develop(dest, configs)
        df.to_csv(dest / "audit.csv", index=False)
        record.write_text(json.dumps(lock(dest), indent=2))
    else:
        old = pd.read_csv(root / "dev/folds.csv")
        new = pd.read_csv(dest / "folds.csv")
        pd.testing.assert_frame_equal(
            old[old["mode"].isin(modes)].reset_index(drop=True),
            new[new.cut < 20260101].reset_index(drop=True),
        )
        df = run(dest, configs, False)
        stats = []
        for r in df.itertuples():
            f = r.case + "_orders.csv"
            if r.name == "Day5":
                for file in [f, r.case + "_nav.csv"]:
                    pd.testing.assert_frame_equal(
                        pd.read_csv(dest / r.name / file),
                        pd.read_csv(BASE.parent / "leg1_r4" / stage / r.name / file),
                        check_exact=True,
                    )
            stats.append(concentration(pd.read_csv(dest / r.name / f)))
        df = pd.concat([df, pd.DataFrame(stats)], axis=1)
        df.to_csv(dest / "results.csv", index=False)
    print(
        df[["name", "case", "ret", "dd", "buy1", "pnl1", "without_best"]].to_string(
            index=False
        )
    )
    print(record.read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
