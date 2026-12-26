import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from types import SimpleNamespace
import pandas as pd
import pytest
from dh.research.portfolio import Overlay, rotation, leaders, FUNDS
from dh.sim.minute_fills import Policy, match, replay
from dh.sim.account import Bar


def minute(px):
    return SimpleNamespace(low=px, high=px, close=px, amount=px * 2000000, vol=2000000)


def test_sector_lag_ties_and_solo():
    u = pd.DataFrame(
        dict(
            trade_date=["a"] * 4,
            ts_code=list("ABCD"),
            industry=["s", "s", "s", "t"],
            limit_times=[1, 2, 2, 1],
            first_time=["093000", "110000", "100000", "100000"],
            fd_amount=1,
            float_mv=10,
        )
    )
    b = leaders(u, ["a", "b"]).set_index("ts_code")
    assert b.decision.eq("b").all()
    assert b.role.to_dict() == dict(A="follower", B="follower", C="leader", D="solo")


def test_weight_cap_drawdown_and_budget():
    o = Overlay({("x", "d"): "leader"}, {"d": 0.6}, {}, dynamic=True, tilt=True)
    assert o.weight("x", "d", 0) == 0.35
    assert o.weight("x", "d", -0.05) == pytest.approx(0.1875)


def test_rotation_only_reads_prior_close_and_waits_for_month():
    idx = [
        "20250101",
        "20250102",
        "20250103",
        "20250201",
        "20250202",
        "20250203",
        "20250301",
    ]
    x = pd.DataFrame({"a": [1, 2, 3, 1, 5, 6, 7], "b": [1] * 7}, index=idx)
    d = rotation(x, idx[3:], 1, 2, 2)
    assert list(d.values()) == ["a", None, None, "a"]
    x.iloc[3:] = 0
    assert rotation(x, idx[3:], 1, 2, 2)[idx[3]] == "a"


def test_fund_tick_and_no_reuse_on_rotation():
    assert match({36: minute(1.234)}, 36, 100, 1300, True, Policy(), 1000)[2] == [
        (36, 100, 1.236)
    ]
    a, b = FUNDS[:2]
    days = list("xyz")
    overlay = Overlay({}, {}, dict(x=a, y=b, z=b))
    market = {(c, d): Bar(2, 1, 2.2, 1.8, 0, 0, 0, 0) for c in [a, b] for d in days}
    paths = {k: {35: minute(2), 36: minute(2)} for k in market}
    v, t = replay(
        days, market, paths, {}, {}, {}, Policy(), "veto", True, overlay=overlay
    )
    assert [(r["day"], r["code"], r["side"]) for r in t] == [
        ("x", a, "buy"),
        ("y", a, "sell"),
        ("z", b, "buy"),
    ]
    assert v[1]["positions"] == 0 and v[2]["fund_value"] > 0


def test_trim_once_and_keep_remainder():
    days = list("abcd")
    market = {("X", d): Bar(11 if d < "c" else 10, 1, 11, 9, 0, 0, 0, 0) for d in days}
    paths = {
        ("X", d): {
            31: minute(10),
            35: minute(9.5 if d == "a" else 10.9),
            36: minute(9.5 if d == "a" else 10.9),
        }
        for d in days
    }
    v, t = replay(
        days,
        market,
        paths,
        {"a": ["X"]},
        {},
        {},
        Policy(),
        "veto",
        False,
        overlay=Overlay({}, {}, {}, trim=True),
    )
    assert [r["status"] for r in t] == ["buy", "partial_sell", "sell"]
    assert t[1]["trim"] and t[1]["first"] == 36 and t[1]["qty"] == 300
    assert t[2]["day"] == "d" and t[2]["qty"] == 700
    assert v[-1]["equity"] == pytest.approx(50000 + t[1]["pnl"] + t[2]["pnl"])
