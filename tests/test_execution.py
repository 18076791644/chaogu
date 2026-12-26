import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import pytest
from dh.sim.account import Bar
from dh.sim.minute_fills import Policy, match, replay
from dh.research.sell_open import sentiment


def bar(price=10.0, volume=200000):
    return SimpleNamespace(
        low=price, high=price, close=price, amount=price * volume, vol=volume
    )


def test_limit_capacity_delay():
    path = {35: bar(), 36: bar(10.11), 37: bar(10, 39999), 38: bar(10, 19999)}
    assert match(path, 36, 300, 1010, True, Policy())[2] == [(37, 100, 10.01)]
    assert match(path, 36, 300, 1010, True, Policy(delay=2))[0] == 0
    assert match({31: bar(9)}, 31, 100, 901, False, Policy())[0] == 0


def simulate(rule, score, vol=200000, block=False):
    days = ["a", "b", "c"]
    daily = {("X", d): Bar(11, 1, 11, 9, 0, 0, 0, 0) for d in days}
    minutes = {
        ("X", "a"): {35: bar(), 36: bar()},
        ("X", "b"): {31: bar(10.8), 36: bar(10, vol)},
        ("X", "c"): {31: bar()},
    }
    return replay(
        days,
        daily,
        minutes,
        {"a": ["X"]},
        {"a": block},
        {("X", "b"): score},
        Policy(),
        rule,
        True,
    )


def test_pending_order_survives_new_seal():
    nav, t = simulate("veto", -0.02, 20000)
    assert [r["status"] for r in t] == ["buy", "partial_sell", "sell"]
    assert t[1]["detail"] == str([(36, 100, 9.99)])
    assert t[2]["first"] == 31
    assert nav[-1]["equity"] == pytest.approx(50000 + t[1]["pnl"] + t[2]["pnl"])


def test_935_forecast_never_sells_at_open():
    assert simulate("model", -0.005)[1][1]["first"] == 36
    assert simulate("veto", -0.005)[0][-1]["positions"] == 1
    assert simulate("veto", -0.01)[1][1]["day"] == "b"
    assert simulate("model", 0, block=True)[1][0]["status"] == "risk"


def test_regime_known_on_next_session(monkeypatch):
    df = pd.DataFrame(
        dict(
            trade_date=list("abc"),
            state=["退潮", "正常", "正常"],
            prem_close=[1, 1, -1],
            breadth=[1, 0.3, 0.2],
        )
    )
    monkeypatch.setattr(pd, "read_parquet", lambda _: df)
    r = sentiment(list("abc")).dropna(subset=["decision"])
    assert dict(zip(r.decision, r.risk)) == {"b": True, "c": False}
