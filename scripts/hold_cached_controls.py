from pathlib import Path
import duckdb as db, pandas as pd, numpy as np

d = Path("D:/vibecoding_project/p1/dragon_hunter_pc/data/derived")
b = Path("../audit_free/hold_free")
o = b.parent / "autopsy"

from dh.research import (
    portfolio as pf,
    selection as s,
    four_models as fm,
    active_rotation as v8,
    breakout_v11 as v11,
    integrated as ig,
)
from dh.pulse import backtest as bt
from dh.data.duck import DERIVED_DIR

assert d.resolve() == DERIVED_DIR.resolve()
dest = o / "cached"
dest.mkdir(exist_ok=True)
exclude = ["winner_rate", "chip_conc", "auc_ratio"]
folds = []
t = pd.read_parquet(d / "timing_v1/research_936.parquet").rename(
    columns={"buy_day": "dt"}
)
fm.train(
    t,
    "label",
    [k for k in fm.FEATURES if k not in exclude]
    + ["gain", "strength", "amplitude", "from_open", "recent_value"],
    "known",
    folds,
    start="20250701",
    out=dest,
)
x = (
    pd.read_parquet(d / "four_models/entry_eval.parquet")
    .drop(columns="prior_score")
    .merge(t[["ts_code", "dt", "p_label"]], on=["ts_code", "dt"], validate="1:1")
    .rename(columns={"p_label": "prior_score"})
)
for k, known in [("seal", "dt"), ("break", "dt"), ("premium", "next_day")]:
    fm.train(
        x,
        k,
        [c for c in fm.ENTRY if c not in exclude],
        known,
        folds,
        start="20250701",
        out=dest,
    )


def core(z):
    return s.strength_filter(z, fm.selections(z, "20250701")["combined"])


orig = core(pd.read_parquet(o / "full/scored.parquet"))
alt = core(x[x.dt >= "20250701"].copy())
x.to_parquet(dest / "first.parquet")
full = pd.read_csv(o / "full/extra.csv", dtype={"dt": str})
m = pd.read_parquet(o / "full/morning.parquet")
flags = v8.regimes()
keys = ["ts_code", "dt"]
v11.FIELDS = [k for k in v11.FIELDS if k not in v11.timed.THEME + ["lag_flow"]]
pred = v11.walk(pd.read_parquet(v11.OUT / "training.parquet"), dest)
original = v8.gate(v8.select(v8.features(), "surge"), flags)[keys].assign(decision=35)
late = v11.plans(pred, original, flags)["late60"].query("decision==60")
growth = pd.concat([original, late]).drop_duplicates("dt")
market = pd.read_parquet(ig.OUT / "market.parquet")
late = ig.plans(m, growth)["confirmation20"]
late = late[late.dt.isin(market[market.breadth_median >= 0.2].dt)]


def replace(field, mask=True):
    a = (
        m[m.dt.isin(original.dt)]
        .sort_values(["dt", field, "ts_code"], ascending=[True, False, True])
        .drop_duplicates("dt")
    )
    a = a[a.dt.isin(market[market.breadth_median >= 0.2].dt)]
    if mask:
        a = a[a.clean]
    return pd.concat(
        [a[keys].assign(decision=35), full[full.decision == 60]], ignore_index=True
    )


allp = {
    "baseline": full,
    "leader": replace("leader"),
    "no_confirm": replace("score"),
    "no_theme_flow": late,
}
m["combined"] = 0.8 * m.score + 0.2 * m.confirmation
allp["no_morning_veto"] = replace("combined", False)
check = replace("combined")
assert set(map(tuple, check[keys].values)) == set(map(tuple, full[keys].values))


# Matched 2x2x2, using the same availability, account and frozen decision clocks.
def swap_late(plan):
    return pd.concat(
        [plan[plan.decision == 35], late[late.decision == 60]], ignore_index=True
    )


allp["leader_plain_late"] = swap_late(allp["leader"])
m["neutral_auction"] = m.combined + 0.2 * (0.5 - m.auction_score.fillna(0.5)) / 7
allp["neutral_auction"] = replace("neutral_auction")
v = pd.read_parquet(d / "v14_risk_chips.parquet")
allow = growth[growth.decision == 60]
allow = allow[allow.dt.isin(market[market.breadth_median >= 0.2].dt)]
allp["no_veto"] = pd.concat([allp["no_morning_veto"].query("decision==35"), allow])
ex = pd.read_parquet(o / "full/exit/exit.parquet").dropna(subset=["score"])
scores = {(r.ts_code, r.decision): r.score for r in ex.itertuples()}
for name, base, sets in [("ref", orig, allp), ("no_chips_auction", alt, allp)]:
    folder = dest / name
    folder.mkdir(exist_ok=True)
    env, base, w, _ = pf.prepare(base, scores)
    v11.extend(env, list(sets.values()))
    budget = bt.Budget(
        w.roles,
        w.breadth,
        {},
        True,
        True,
        True,
        budget=0.30,
        portion=0.20,
        moving=v8.stops(),
    )
    bt.run_suite(
        folder,
        env,
        base,
        budget,
        *bt.events(env[0]),
        {k: v.assign(pulse=False) for k, v in sets.items()}
    )
    print(
        pd.read_csv(folder / "summary.csv").query("condition=='normal'")[
            ["strategy", "ret", "n", "base", "extra", "stale"]
        ]
    )
