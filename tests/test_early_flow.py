import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import pytest
from dh.research.early_flow import EDGE_COLS, SECTOR_COLS, pick, sectors, risk_scale
from dh.sim.minute_fills import replay, Policy
from dh.sim.account import Bar
from types import SimpleNamespace


def test_no_future_predictors():
    assert not set(EDGE_COLS + SECTOR_COLS) & {
        "outcome",
        "later",
        "hit",
        "final_net",
        "final_gross",
        "future_rank",
        "next_flow",
        "flow_rank",
        "rest",
    }
    x = pd.DataFrame(
        [
            dict(
                dt=d,
                sector=s,
                gain=0.03,
                surge=1,
                cash5=1,
                final_net=int(s),
                final_gross=1,
                later=0.02,
                hit=False,
            )
            for d in "abc"
            for s in "12"
            for i in range(8)
        ]
    )
    a = sectors(x, list("abc"))
    x.loc[x.dt == "b", ["final_net", "later", "hit"]] = [-100, -0.1, True]
    b = sectors(x, list("abc"))
    pd.testing.assert_frame_equal(
        a.loc[a.dt == "b", ["pre_rank", "hot"]], b.loc[b.dt == "b", ["pre_rank", "hot"]]
    )


def test_signal_cutoffs():
    y = pd.DataFrame(
        dict(
            dt=["a"] * 4,
            ts_code=list("abcd"),
            gain=[0.02, 0.04, 0.0401, 0.03],
            sealed=[False, False, False, True],
            score=[1, 2, 3, 4],
            hot=1,
            strength=0.01,
            surge=2,
        )
    )
    assert pick(y).ts_code.tolist() == ["b"]
    assert pick(y.iloc[:1]).ts_code.tolist() == ["a"]
    assert risk_scale(-0.05) == pytest.approx(0.75)
    assert risk_scale(-0.04999) - risk_scale(-0.05001) < 0.001


def test_cap_cannot_chase_and_does_not_erase_falling_fills():
    def m(p):
        return SimpleNamespace(close=p, high=p, low=p, vol=200000, amount=200000 * p)

    k = ("X", "a")
    args = (
        ["a"],
        {k: Bar(10.1, 1, 11, 9, 0, 0, 0, 0)},
        {k: {35: m(10.39), 36: m(10.41), 37: m(10.1)}},
        {"a": ["X"]},
        {},
        {},
        Policy(),
        "veto",
        False,
    )
    _, orders = replay(*args, entry_caps={k: 1040})
    assert orders[0]["limit"] == 10.40
    assert orders[0]["detail"].startswith("[(37,")
    assert orders[0]["amount"] / orders[0]["qty"] < 10.2
