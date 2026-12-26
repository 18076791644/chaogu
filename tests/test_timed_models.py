from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import pytest
from dh.research.early_models import TASKS, choose, rank, train_mask, HOLD
from dh.sim.account import Bar
from dh.sim.minute_fills import Policy, replay


def test_no_overlap():
    x = pd.DataFrame(
        dict(dt=["20260629"] * 4, known=["20260630", HOLD, "20260702", None])
    )
    assert train_mask(x, HOLD).tolist() == [True, False, False, False]
    for cols in TASKS.values():
        assert not set(cols) & (
            set(TASKS) | {"remain", "buy_proxy", "known", "f5", "f15", "f30", "lost"}
        )


def test_later_signal_cannot_replace_first():
    x = pd.DataFrame(
        dict(
            dt=["a"] * 3,
            ts_code=["X", "Y", "Z"],
            decision=[35, 45, 60],
            gain=0.03,
            p_net=[-0.001, 0.001, 0.003],
            score=[0.89, 0.71, 0.99],
        )
    )
    assert choose(x).ts_code.tolist() == ["Y"]
    x.loc[0, "p_net"] = 0.01
    assert choose(x).ts_code.tolist() == ["X"]


def test_rank_is_local_and_damage_inverted():
    df = pd.DataFrame(
        dict(
            dt=["a"] * 3,
            decision=[35, 35, 45],
            relative=0,
            distance=0,
            cash_now=1,
            abnormal=1,
            lag_flow=1,
        )
    )
    for k in TASKS:
        df["p_" + k] = [0.1, 0.2, 0.15]
    q = rank(df)
    assert q.r_failure.tolist() == [1, 0.5, 1]
    assert q.r_launch.tolist() == [0.5, 1, 1]


@pytest.mark.parametrize("observed", [35, 45, 60])
def test_order_after_completed_bar(observed):
    def minute(p):
        return SimpleNamespace(low=p, high=p, close=p, amount=p * 200000, vol=200000)

    k = ("X", "a")
    path = {
        35: minute(9),
        observed: minute(10),
        observed + 1: minute(10),
        observed + 2: minute(10),
    }
    _, orders = replay(
        ["a"],
        {k: Bar(10, 1, 11, 9, 0, 0, 0, 0)},
        {k: path},
        {"a": ["X"]},
        {},
        {},
        Policy(delay=1),
        "veto",
        False,
        entry_times={k: observed},
    )
    assert orders[0]["first"] == observed + 1
    assert orders[0]["detail"].startswith(f"[({observed+2},")
    assert orders[0]["limit"] == 10.1
