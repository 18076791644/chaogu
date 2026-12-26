from pathlib import Path
from types import SimpleNamespace as NS
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import pytest
from dh.research.book_study import BookOverlay, sell_clock, sleeves
from dh.sim.minute_fills import Policy, replay
from dh.sim.account import Bar


def test_book_weight_and_confirmation():
    o = BookOverlay(
        {},
        {"a": 0.6},
        {},
        rules={("X", "a"): NS(active=True)},
        backing={("Z", "a")},
        cut=0.5,
    )
    assert o.weight("X", "a", 0) == 0.2
    assert o.weight("Y", "a", 0) == 0.1
    assert o.weight("Z", "a", 0) == 0.2


def test_early_signal_priority():
    s = pd.DataFrame(
        dict(
            rule=["gap", "bottom", "monster"],
            decision=[35, 35, 45],
            ts_code=["X", "Y", "Z"],
            dt=["a"] * 3,
        )
    )
    assert sleeves(s).ts_code.tolist() == ["X", "Y"]


def minute(px):
    return NS(close=px, high=px, low=px, vol=200000, amount=200000 * px)


def test_fifth_session_uses_future_tail_bar():
    days = list("abcde")
    m = {("X", d): Bar(10, 1, 11, 9, 0, 0, 0, 0) for d in days}
    p = {
        k: {35: minute(10), 36: minute(10), 350: minute(10), 351: minute(10.5)}
        for k in m
    }
    rule = sell_clock({("X", "a"): NS(rule="pullback")}, {}, {})
    v, t = replay(
        days, m, p, {"a": ["X"]}, {}, {}, Policy(), "veto", False, exit_clock=rule
    )
    assert len(t) == 2 and t[-1]["day"] == "e" and t[-1]["first"] == 351
    assert t[-1]["detail"].startswith("[(351,")
    assert v[-1]["equity"] == pytest.approx(50000 + t[-1]["pnl"])


def test_stops_and_broken_limit():
    rule = sell_clock(
        {("X", "a"): NS(rule="pullback")}, {("X", "b"): 11}, {("X", "b"): 9.5}
    )
    b = Bar(10, 1, 11, 9, 0, 0, 0, 0)
    pos = dict(entry="a")
    assert rule("X", "b", 1, pos, b, {35: minute(9.4)}, False) == 36
    assert rule("X", "b", 1, pos, b, {35: minute(10), 350: minute(10.8)}, False) == 351
    assert rule("X", "b", 1, pos, b, {35: minute(10), 350: minute(11)}, False) == 0
    assert rule("Y", "b", 1, pos, b, {}, False) is None
