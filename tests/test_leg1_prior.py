import pandas as pd
import pytest
from dh.free_v4.prior import targets, mature, choose, MODES
from dh.sim.account import Bar


def bar(close=9, high=10, low=8, px=9):
    return Bar(close, 1, 10, 8, px, low, high, 5)


def test_pending_and_maturity():
    locked = bar(8, 8, 8, 8)
    path = list(enumerate([locked, bar(10), bar(), bar(), locked, bar()], 1))
    y = targets(bar(), path)
    assert y["blocked"] == (1, 1)
    assert y["hold"][1] == 2 and y["hold"][0] < 0
    assert y["day5"][1] == 6
    assert y["jackpot"] == (0, 2)
    assert "day5" not in targets(bar(), path[:5])


def test_chain_cap_and_missing():
    path = list(enumerate([bar(10)] * 6, 1))
    y = targets(bar(10), path)
    assert y["chain"] == (1, 2)
    assert y["hold"] == y["day5"] and y["hold"][1] == 5
    assert targets(bar(10, 10, 10, 10), path) == {}
    assert "blocked" not in targets(bar(), [(1, None)])


def test_cut_is_strict():
    z = pd.DataFrame(
        dict(
            dt=["20250401"] * 3,
            date_hold=["20250630", "20250701", None],
            y_hold=[1, 2, 3],
        )
    )
    assert mature(z, "hold", "20250701").index.tolist() == [0]


def test_choose_worst_increment():
    rows = [("Free_Max", "normal", 0.3), ("Free_Max", "stress", 0.1)]
    for m in MODES:
        rows.extend(
            [
                ("test_" + m, "normal", 0.31 if m == "risk" else 0.5),
                ("test_" + m, "stress", 0.12 if m == "risk" else 0.09),
            ]
        )
    assert choose(pd.DataFrame(rows, columns=["name", "case", "ret"])) == "risk"
