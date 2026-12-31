from types import SimpleNamespace
import pytest
from dh.sim.account import Bar
from dh.sim.minute_fills import replay, Policy, WindowRules


def session(rules, sealed=False, late=True):
    codes = list("abcdefg")
    market = {(k, "d"): Bar(10, 1, 11, 9, 0, 0, 0, 0) for k in codes}
    prices = {}
    for i, k in enumerate(codes):
        at = 60 if late and k == "g" else 35
        prices[k, "d"] = {at: SimpleNamespace(close=11 if sealed and i < 5 else 10)}
        if i >= 5:
            prices[k, "d"][at + 1] = SimpleNamespace(
                high=10, low=10, amount=10000000, vol=1000000
            )
    nav, t = replay(
        ["d"],
        market,
        prices,
        {"d": codes},
        {},
        {},
        Policy(),
        "veto",
        False,
        entry_times={("g", "d"): 60} if late else {},
        window_rules=rules,
    )
    assert nav[0]["cash"] >= 0
    return t


def test_precheck_does_not_consume_slot():
    assert session(None, True)[5]["status"] == "held_or_full"
    assert session(WindowRules(True, True), True)[5]["status"] == "buy"


def test_concurrent_orders_release_only_in_later_window():
    t = session(WindowRules(True, True))
    assert t[5]["status"] == "held_or_full" and t[6]["status"] == "buy"
    assert session(WindowRules(True, True), late=False)[6]["status"] == "held_or_full"


def test_reservation_independent_of_later_signal():
    rule = WindowRules(True, True, 0.20)
    assert session(rule)[4]["status"] == "reserved_slot"
    assert session(rule)[:6] == session(rule, late=False)[:6]


def test_cash_commitment_does_not_reuse_unfilled_cash():
    from dh.free_hold.account import Budget

    class Large(Budget):
        def weight(self, *args):
            return 0.7

    market = {(k, "d"): Bar(10, 1, 11, 9, 0, 0, 0, 0) for k in "ab"}
    prices = {k: {35: SimpleNamespace(close=10)} for k in market}
    _, t = replay(
        ["d"],
        market,
        prices,
        {"d": ["a", "b"]},
        {},
        {},
        Policy(),
        "veto",
        False,
        overlay=Large({}, {}, {}, {}),
        window_rules=WindowRules(True, True),
    )
    assert t[1]["requested"] < t[0]["requested"]
    assert sum(o["requested"] * o["limit"] for o in t) <= 50000
