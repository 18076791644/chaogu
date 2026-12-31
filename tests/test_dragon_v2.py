from pathlib import Path
import sys, json, hashlib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dv2_fit import pick, NAMES, BASE, CONF
from dv2_accept import random_plans
from dv2_account import SplitBudget, Tick
from dv2_run import choose
from dragon_fill import COST, sweep

D = ROOT / "docs/leg1-dragon-v2"


def scores():
    return {
        m: pd.DataFrame(
            dict(
                dt=["20250701"] * 4,
                ts_code=list("abcd"),
                minute=m,
                gap=[-0.01, 0.075, 0.02, 0.08],
                pred=[0.02, 0.01, -0.01, 0.08] if m == 31 else [0.01, -0.01, 0.09, 0.1],
            )
        )
        for m in [30, 31, 32]
    }


def test_open_no_volume_or_same_bar():
    assert set(BASE).isdisjoint(CONF)
    path = {
        30: Tick(None, None, 10, None, None),
        31: Tick(10, 10, 10, 10000000, 1000000),
        32: Tick(10, 10, 10, 10000000, 1000000),
    }
    for i, cost in enumerate(COST):
        assert sweep(path, 30, 100, 1030, 11, cost)[2][0][0] == 31 + i


def test_confirmation_intersection_and_threshold():
    p, g, h = pick(scores(), NAMES[3])
    assert list(p.ts_code) == ["a"] and len(g) == 3 and len(h) == 1
    assert pick(scores(), NAMES[3], cut=0.01)[0].empty
    assert pick(scores(), NAMES[3], width=0.005)[0].ts_code.item() == "d"


def test_pair_keeps_budget_and_frozen_other_legs():
    b = SplitBudget(
        {("a", "d"): "leader", ("b", "d"): "follower"}, {"d": 0.6}, {("c", "d"): 35}, {}
    )
    b.pairs = {"d": "a"}
    assert b.weight("a", "d", 0) == b.weight("b", "d", 0) == 0.175
    assert b.weight("c", "d", 0) == 0.30


def test_placebo_fixed_counts():
    p, g, h = pick(scores(), NAMES[2])
    assert list(p.ts_code) == ["a", "b"] and p.split.all()
    a = list(random_plans(g, p))
    assert len(a) == 500 and all(len({r.ts_code for r in pair}) == 2 for pair in a)
    assert a == list(random_plans(g, p))


def test_dev_lock_and_code_hashes():
    lock = json.loads((D / "lock.json").read_text())
    assert choose(pd.read_csv(D / "dev.csv")) == lock["winner"]
    for k, h in lock["hashes"].items():
        if k.endswith(".py"):
            assert (
                hashlib.sha256(
                    (ROOT / "scripts" / k).read_bytes().replace(b"\r\n", b"\n")
                ).hexdigest()
                == h
                or hashlib.sha256((ROOT / "scripts" / k).read_bytes()).hexdigest() == h
            )


def test_settlement():
    for k in (31, 32):
        f = pd.read_csv(D / f"test-folds{k}.csv")
        assert len(f) == 6 and (f["last"] < f.cut).all()


def test_no1_and_account_reconciliation():
    x = pd.read_csv(D / "audit.csv")
    baseline = x[(x.order == "no1") & (x.start == 20250701)].sort_values("stress")
    assert baseline.ret.tolist() == pytest.approx([0.6298, 0.4138], abs=0.00005)
    t = pd.read_csv(D / "trades.csv")
    for r in x[x.order != "no1"].itertuples():
        y = t[(t.start == r.start) & (t.order == r.order) & (t.stress == r.stress)]
        assert len(y) == r.fills and y.exit.notna().sum() == r.closed
        assert y.loc[y.exit.notna(), "pnl"].sum() == pytest.approx(r.pnl1)
        assert (y.fill_gain >= 0.095 - 1e-10).sum() == r.high
        assert (y.streak >= 3).sum() == r.three + r.four + r.five_plus


def test_null_distributions_and_grid():
    x = pd.read_csv(D / "draws.csv", float_precision="round_trip")
    for r in pd.read_csv(D / "stats.csv", float_precision="round_trip").itertuples():
        a = x[(x.pool == r.pool) & (x.start == r.start) & (x.stress == r.stress)]
        assert len(a) == a.draw.nunique() == 500
        assert (1 + sum(a.ret >= r.ret)) / 501 == pytest.approx(r.p)
    assert len(pd.read_csv(D / "grid.csv")) == 36
