"""Quarterly ridge prediction on broad pools. No references to audit data."""

import numpy as np
import pandas as pd
from dv2_account import Engine
from dv2_raw import ROOT
from dragon_rules import sentiment
from dragon_data import LOCK, DEV, END

NAMES = ["auc_open_top1", "auc_confirm_top1", "auc_confirm_top2", "auc_2min_hold"]
BASE = "gap auc_link early reopen locked_share premium multi seal advance_rate space".split()
CONF = "log_ratio30 share30 rise support fade log_flow".split()
SEED = 20261231


def bounds(x, width=0):
    return x.gap.between(-0.01 - width - 1e-10, 0.075 + width + 1e-10)


def train(x, t, e, test):
    F = BASE + (CONF if t != 30 else [])
    dest = ROOT / ("test" if test else "dev")
    cuts = ["20250701", "20251001"] + (
        ["20260101", "20260401", "20260701", "20261001"] if test else []
    )
    a = x[bounds(x) & x.dt.lt(cuts[-1])].copy()
    a["y"], a["settled"] = zip(*(e.label(r) for r in a.itertuples()))
    a[["ts_code", "dt", "y", "settled"]].to_parquet(dest / f"labels{t}.parquet")
    logs = []
    for cut in cuts:
        g = a[a.settled.fillna("99999999").lt(cut) & a.y.notna() & a.dt.lt(cut)]
        assert len(g) >= 100 and g.settled.max() < cut
        med = g[F].median().fillna(0)
        v = g[F].fillna(med)
        mean = v.mean()
        scale = v.std(ddof=0).replace(0, 1)

        def transform(frame):
            return ((frame[F].fillna(med) - mean) / scale).clip(-4, 4).to_numpy(float)

        X = transform(g)
        y = g.y.to_numpy(float)
        w = np.linalg.solve(X.T @ X + 100 * np.eye(len(F)), X.T @ (y - y.mean()))
        end = (pd.Timestamp(cut) + pd.DateOffset(months=3)).strftime("%Y%m%d")
        mask = x.dt.between(cut, end, inclusive="left")
        x.loc[mask, "pred"] = transform(x[mask]) @ w + y.mean()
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
    pd.DataFrame(logs).to_csv(dest / f"folds{t}.csv", index=False)
    use = x[x.dt.ge(DEV) & sentiment(x)].copy()
    assert use.pred.notna().all()
    return use


def setup(test, name=None):
    clocks = {
        NAMES[0]: [30],
        NAMES[1]: [31],
        NAMES[2]: [31],
        NAMES[3]: [31, 32],
        None: [30, 31, 32],
    }[name]
    data = {
        t: pd.concat(
            [
                pd.read_parquet(ROOT / s / f"panel{t}.parquet")
                for s in (["dev", "test"] if test else ["dev"])
            ],
            ignore_index=True,
        )
        for t in clocks
    }
    pool = pd.concat(data.values()).drop_duplicates(["dt", "ts_code"])
    assert pool.dt.max() <= (END if test else LOCK)
    print("account", len(pool), flush=True)
    e = Engine(pool, test)
    scores = {}
    for t, x in data.items():
        print("fit", t, flush=True)
        scores[t] = train(x, t, e, test)
    return e, scores


def pick(scores, name, width=0, cut=0):
    t = 30 if name == NAMES[0] else 32 if name == NAMES[3] else 31
    g = scores[t]
    g = g[bounds(g, width)].copy()
    if t == 32:
        g = g.merge(
            scores[31][["dt", "ts_code", "pred"]].rename(
                columns={"pred": "first_pred"}
            ),
            on=["dt", "ts_code"],
            validate="1:1",
        )
        g["pred"] = g[["pred", "first_pred"]].min(axis=1)
    g["split"] = name == NAMES[2]
    g = g.sort_values(["dt", "pred", "ts_code"], ascending=[True, False, True])
    positive = g[g.pred > cut]
    picks = positive.groupby("dt").head(2 if name == NAMES[2] else 1)
    return picks, g[g.dt.isin(picks.dt)], positive
