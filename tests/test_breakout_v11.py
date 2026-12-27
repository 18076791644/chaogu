import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dh.research import breakout_v11 as b


def test_first_decision_is_not_replaced_by_later_score():
    x = pd.DataFrame(
        dict(
            ts_code=["a", "b", "c"],
            dt="d",
            decision=[60, 45, 45],
            score=[0.99, 0.1, 0.2],
        )
    )
    assert b.choose(x).ts_code.tolist() == ["c"]
    assert list(b.choose(x).columns) == ["ts_code", "dt", "decision"]


def test_late_sizing_key():
    o = b.Sized({}, {}, {}, late=frozenset({("a", "d")}), portion=0.05)
    assert o.weight("a", "d", 0) == 0.05
    assert o.weight("a", "e", 0) == 0.2


def test_future_data_guard():
    with pytest.raises(ValueError):
        b.walk(pd.DataFrame(dict(prev=["20250102"], dt=["20250102"])))
    assert not set(b.FIELDS).intersection(
        {
            "known",
            "net",
            "filled",
            "failure",
            "leading",
            "launch",
            "persistence",
            "remain",
            "buy_proxy",
        }
    )


def test_late_execution():
    from dh.sim.account import Bar
    from types import SimpleNamespace

    day = "20260105"
    path = {
        m: SimpleNamespace(close=10, high=10, low=10, amount=5e6, vol=500000)
        for m in [35, 36, 60, 61]
    }
    env = (
        [day],
        {("X", day): Bar(10, 1, 11, 9, 0, 0, 0, 0)},
        {("X", day): path},
        {day: False},
        {},
    )
    o = b.Sized({}, {}, {}, late=frozenset({("X", day)}), portion=0.05)
    plan = pd.DataFrame(dict(dt=[day], ts_code=["X"]))
    row, _ = b.v8.simulate(env, {}, o, plan, entry_times={("X", day): 60})
    assert row["open_end"] == 1 and row["exposure"] < 0.051
    del path[61]
    row, _ = b.v8.simulate(env, {}, o, plan, entry_times={("X", day): 60})
    assert row["open_end"] == 0
