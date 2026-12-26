import sys
from pathlib import Path
from dataclasses import replace
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dh.sim.account import Bar, simulate, outcome
from dh.research.attribution import split
from dh.research.timing import choose, BASELINE
from dh.research.intraday_model import fit

b = Bar(10.0, 1.0, 11.0, 9.0, 10.0, 9.8, 10.2, 5)


def test_two_windows_no_recycling_and_same_label():
    days = ["a", "b", "c"]
    market = {("x", "b"): b, ("x", "c"): b, ("y", "c"): b}
    exit_market = {("x", "c"): replace(b, vwap=10.5, high=10.7)}
    nav, t = simulate(
        days, market, {"b": ["x"], "c": ["y"]}, 10000, 1, exit_market=exit_market
    )
    assert [x["status"] for x in t] == ["buy", "sell", "no_slot"]
    assert t[1]["px"] == 10.48
    r, when = outcome("x", 0, days, market, exit_market=exit_market)
    assert when == "c"
    assert r == pytest.approx((nav[-1]["equity"] - 10000) / (10000 - nav[1]["cash"]))


def test_hold_only_prior_seal_then_pending_exit():
    days = list("abcd")
    locked = replace(b, vwap=9, high=9, low=9)
    bars = {
        ("x", "a"): replace(b, close=11),
        ("x", "b"): b,
        ("x", "c"): replace(b, close=11),
        ("x", "d"): b,
    }
    exits = {("x", "c"): locked, ("x", "d"): b}
    nav, t = simulate(days, bars, {"a": ["x"]}, exit_market=exits, hold_sealed=True)
    assert [x["status"] for x in t] == ["buy", "locked_down", "sell"]
    assert t[-1]["held"] == 3
    assert nav[-1]["positions"] == 0


def test_time_cap_and_near_limit():
    days = list("abcdefg")
    bars = {("x", d): replace(b, close=11) for d in days}
    _, t = simulate(days, bars, {"a": ["x"]}, hold_sealed=True)
    assert t[-1]["held"] == 5
    bars["x", "a"] = replace(b, close=10.99)
    _, t = simulate(days, bars, {"a": ["x"]}, hold_sealed=True)
    assert t[-1]["held"] == 1


def test_attribution_factor_and_mismatch():
    z = pd.DataFrame(
        [
            dict(
                close=10,
                entry_mid=9.9,
                qty=100,
                exit_open=5.2,
                factor=2,
                exit_mid=5.3,
                entry_fill=9.91,
                exit_fill=5.29,
                fees=11,
                pnl=56,
            )
        ]
    )
    row = split(z).iloc[0]
    assert row.gap == pytest.approx(40)
    assert row.net == pytest.approx(56)
    with pytest.raises(ValueError):
        split(z.assign(pnl=60))


def test_no_in_bar_signal_and_activity_floor():
    with pytest.raises(ValueError):
        fit([], {}, 931, 931)
    assert (
        choose(
            {
                BASELINE: dict(closed=300, equity=40000, dd=-0.2),
                (936, 931, True): dict(closed=179, equity=60000, dd=-0.05),
            }
        )
        == BASELINE
    )
