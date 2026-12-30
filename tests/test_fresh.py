from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from dh.fresh.account import simulate
from dh.fresh.fit import execution
from dh.fresh.relative import calibrate, COLS


def test_calibration_mature_only():
    x = pd.DataFrame(
        dict(slot=935, dt=range(31), maturity=range(1, 32), result=[0.01] * 30 + [10.0])
    )
    assert calibrate([x], 31)[935] == pytest.approx(0.005)
    assert calibrate([x], 30)[935] == 0


def test_no_execution_features():
    assert not set(COLS).intersection(
        "maturity proceeds close lo hi vol vwap slow_vwap buy sell".split()
    )
    assert len(set(COLS)) == len(COLS)


def test_fill_guard():
    x = pd.DataFrame(
        dict(
            px=10.0,
            up_px=11.0,
            down_px=9.0,
            lo=9.99,
            hi=[10.0, 10.11, 10.0, 11.0],
            vol=[20000, 20000, 19999, 50000],
            vwap=10.0,
        )
    )
    _, qty = execution(x, True)
    assert list(qty) == [100, 0, 0, 0]


def test_no_same_day_exit_or_recycling():
    q = np.zeros((2, 4, 2, 5))
    q[:, :, :, 1:3] = [10, 5000]
    marks = np.full((2, 2, 2), 10.0)
    days = ["20250701", "20250702"]

    def pick(code):
        return SimpleNamespace(
            ts_code=code, px=10.0, edge=0.1, downside=0.0001, buy=10.0, buy_qty=5000
        )

    picks = {(days[0], 935): [pick("A")], (days[1], 935): [pick("B")]}
    _, v, l = simulate((days, {"A": 0, "B": 1}, q, marks, picks, []), equal=True, cap=1)
    assert list(l.side) == ["buy", "sell"]
    assert list(l.day) == days
    assert v.cash.min() >= 0


def test_empty():
    stats, _, _ = simulate((["20250701"], {}, None, None, {}, []))
    assert stats["ret"] == 0 and stats["count"] == 0
