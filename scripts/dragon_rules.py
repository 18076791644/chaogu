"""Declared once from the training anatomy; no return search over clocks or gates."""

from pathlib import Path
import pandas as pd
import numpy as np
from dragon_data import ROOT, CUT, TRAIN, DEV, LOCK, TEST, END
from dragon_account import Account, report
from dragon_panel import stages

NAMES = ["pulse_1to2", "attack_1to2", "leader_2to3", "dragon_ml"]
F = "gap gain slope fade support log_turnover link early reopen locked_share height premium multi seal advance_rate space".split()
SEED = 20261231
OBS = int((ROOT / "clock.txt").read_text()) if (ROOT / "clock.txt").exists() else None


def panel(test, t):
    parts = [
        pd.read_parquet(ROOT / s / f"panel{t}.parquet")
        for s in (["dev", "test"] if test else ["dev"])
    ]
    x = pd.concat(parts, ignore_index=True)
    assert x.dt.max() <= (END if test else LOCK)
    x["early"] = 1 - x.first_touch / 330
    x["log_turnover"] = np.log1p(x.turnover.clip(0, 3))
    return x


def qualify(x, shift=0):
    x = x[
        (x.px < x.up_limit)
        & (x.support >= -1e-10)
        & (x.fade >= -0.01 - 1e-10)
        & x.prev_cash.gt(0)
        & x.first_touch.notna()
    ].copy()
    one = (x.height == 1) & ~x.oneprice
    x["pulse_1to2"] = (
        one
        & (x.first_touch <= 60)
        & (x.reopen <= 2)
        & x.gap.between(-0.020000001, 0.060000001)
        & (x.slope >= 0.02 + shift - 1e-10)
        & (x.turnover >= 0.2)
    )
    x["attack_1to2"] = (
        one & (x.gain >= 0.065 + shift - 1e-10) & (x.slope > 0) & (x.turnover >= 0.1)
    )
    x["leader_2to3"] = (
        (x.height == 2)
        & ((~x.oneprice) | x.prior_one.eq(False))
        & (x.slope >= 0.01 + shift - 1e-10)
        & (x.turnover >= 0.15)
        & (x.gain > 0)
    )
    x["dragon_ml"] = x[NAMES[:3]].any(axis=1)
    return x[x.dragon_ml].copy()


def sentiment(x):
    votes = (
        (x.seal >= 0.6).astype(int)
        + (x.advance_rate >= 0.20).astype(int)
        + (x.space >= 4).astype(int)
    )
    return (x.premium > 0) & (x.multi > 0) & (votes >= 2)


def pick(base, name, gate="sentiment"):
    x = base[base[name] & base.dt.ge(DEV)].copy()
    x = x[sentiment(x) if gate == "sentiment" else x.index_gate].copy()
    if name == "dragon_ml":
        x["score"] = x.pred
        ranked = x[x.pred > 0]
    else:
        r = (
            x.groupby("dt")[
                [
                    "slope",
                    "link",
                    "early",
                    "locked_share",
                    "gain",
                    "turnover",
                    "support",
                ]
            ]
            .rank(pct=True)
            .fillna(0.5)
        )
        strength = (r.early + r.locked_share) / 2
        if name == NAMES[0]:
            x["score"] = (r.slope + r.link + strength) / 3
        if name == NAMES[1]:
            x["score"] = (r.gain + r.turnover + r.support + strength) / 4
        if name == NAMES[2]:
            x["score"] = (r.slope + r.turnover + r.link + strength + r.gain) / 5
        ranked = x
    y = ranked.sort_values(
        ["dt", "score", "ts_code"], ascending=[True, False, True]
    ).drop_duplicates("dt")
    return y, x[x.dt.isin(y.dt)].sort_values(["dt", "ts_code"])


def fit(z, engine, test):
    dest = ROOT / ("test" if test else "dev")
    cuts = ["20250701", "20251001"] + (
        ["20260101", "20260401", "20260701", "20261001"] if test else []
    )
    x = z[z.dt < cuts[-1]].copy()
    x["y"], x["settled"] = zip(*(engine.label(r) for r in x.itertuples()))
    x[["ts_code", "dt", "y", "settled"]].to_parquet(dest / "labels.parquet")
    models = {}
    logs = []
    for cut in cuts:
        g = x[x.dt.lt(cut) & x.settled.fillna("99999999").lt(cut) & x.y.notna()]
        assert len(g) >= 100 and g.settled.max() < cut
        med = g[F].median().fillna(0)
        v = g[F].fillna(med)
        mean = v.mean()
        scale = v.std(ddof=0).replace(0, 1)
        X = ((v - mean) / scale).clip(-4, 4).to_numpy(dtype=float)
        y = g.y.to_numpy(dtype=float)
        w = np.linalg.solve(X.T @ X + 100 * np.eye(len(F)), X.T @ (y - y.mean()))
        models[cut] = med, mean, scale, w, y.mean()
        logs.append(
            dict(
                cut=cut,
                n=len(g),
                first=g.dt.min(),
                last=g.settled.max(),
                avg=y.mean(),
                **dict(zip(F, w)),
            )
        )
    pd.DataFrame(logs).to_csv(dest / "folds.csv", index=False, lineterminator="\n")
    return models


def predict(z, models):
    x = z.copy()
    for cut, (med, mu, scale, w, intercept) in models.items():
        end = (pd.Timestamp(cut) + pd.DateOffset(months=3)).strftime("%Y%m%d")
        g = x[x.dt.between(cut, end, inclusive="left")]
        X = ((g[F].fillna(med) - mu) / scale).clip(-4, 4).to_numpy(dtype=float)
        x.loc[g.index, "pred"] = X @ w + intercept
    return x


def setup(test, ml=True):
    assert OBS == 32
    z = {}
    for t in [31, 32, 33] if test else [32]:
        x = panel(test, t)
        for j in [-1, 0, 1] if test else [0]:
            z[t, j] = qualify(x, 0.005 * j)
    pool = pd.concat(list(z.values())).drop_duplicates(["dt", "ts_code"])
    print("cache", len(pool), flush=True)
    e = Account(pool, test)
    if ml:
        models = fit(z[32, 0], e, test)
        z = {k: predict(v, models) for k, v in z.items()}
    return e, z
