from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import pytest
from dataclasses import replace
from dh.data.duck import connect
from dh.sim.account import Bar, simulate
from dh.research.auction_audit import compare
from dh.research.four_models import ENTRY, EXIT, selections
from dh.research.four_stress import Restricted

b = Bar(10.0, 1.0, 11.0, 9.0, 10.0, 9.5, 10.5, 5)


def test_range_comparison_counts_identical_rows(tmp_path):
    a, bfile = tmp_path / "full.parquet", tmp_path / "partial.parquet"
    pd.DataFrame(dict(price=[1, 1, 2])).to_parquet(a, index=False)
    pd.DataFrame(dict(price=[2, 1])).to_parquet(bfile, index=False)
    with connect() as c:
        assert compare(c, a, bfile) == (3, 2, 1, 0)


def test_previous_close_signal_only_and_pending_sell():
    bars = {("x", d): b for d in "abcde"}
    bars["x", "c"] = replace(b, high=9.0, low=9.0, vwap=9.0)
    decisions = {("x", "a"): True, ("x", "c"): True}
    _, t = simulate(list("abcde"), bars, {"a": ["x"]}, hold_decisions=decisions)
    assert [(r["day"], r["status"]) for r in t] == [
        ("a", "buy"),
        ("c", "locked_down"),
        ("d", "sell"),
    ]
    _, t = simulate(
        list("abcde"), bars, {"a": ["x"]}, hold_decisions={("x", "b"): True}
    )
    assert t[-1]["day"] == "b"


def test_feature_boundaries():
    assert not set(ENTRY) & {
        "sealed",
        "touch",
        "high",
        "final_px",
        "premium",
        "day_value",
        "next_open",
        "next_day",
        "delay",
        "label",
        "prior_score",
    }
    assert not set(EXIT) & {
        "next_open",
        "next_day",
        "premium",
        "delay",
        "after",
        "next_factor",
    }


def test_gates_use_predictions_only():
    x = pd.DataFrame(
        dict(
            ts_code=list("abcde"),
            dt="20260105",
            prior_score=[1, -1, 1, 1, 1],
            p_seal=[0.5, 0.6, 0.1, 0.5, 0.5],
            ref_seal=0.2,
            p_break=[0.1, 0.1, 0.1, 0.4, 0.1],
            ref_break=0.3,
            p_premium=[1, 1, 1, 1, -1],
        )
    )
    a = selections(x)
    assert a["combined"] == {"20260105": ["a"]}
    assert a["three"] == {"20260105": ["b", "a"]}
    assert selections(x.assign(final_px=0, seal=0, premium=0)) == a


def test_touch_sensitivity_preserves_mark():
    x = replace(b, high=11.0)
    assert Restricted({"a": x}, "no_touch").get("a") == replace(x, bars=0)
    assert Restricted({"a": x}, "worst").get("a").vwap == 11
