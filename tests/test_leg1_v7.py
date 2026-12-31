import pandas as pd
import pytest
from dh.free_v4.v7 import first, signals, training
from dh.free_v4.v7_labels import outcome, Bar, Budget, Policy


def sample():
    return signals(
        pd.DataFrame(
            dict(
                ts_code=list("abcde"),
                dt=["01"] * 5,
                p_prior=[0.03, 0.02, 0.01, -0.01, -0.02],
                p_seal=[0.9, 0.7, 0.5, 0.3, 0.1],
                p_break=[0.1, 0.2, 0.3, 0.4, 0.5],
                uniform=[5, 4, 3, 2, 1],
                gain=[0.074, 0.08, 0.09, 0.03, 0.01],
                ref_seal=0.2,
                ref_break=0.3,
                p_premium=[0.03, 0.01, 0.005, 0, -0.01],
                D=float("nan"),
                E=float("nan"),
            )
        )
    )


def test_relative_and_floor():
    a = sample()
    assert first(a, "V6").ts_code.tolist() == ["b"]
    assert first(a, "V7B").ts_code.tolist() == ["a"]
    assert first(a, "V7F").ts_code.tolist() == ["a"]
    a.loc[0, "p_prior"] = 0
    assert first(a, "V7F").empty


@pytest.mark.parametrize("m", ["V7D", "V7E"])
def test_cold_start_and_abstain(m):
    a = sample()
    pd.testing.assert_frame_equal(first(a, m), first(a, "V6"))
    assert first(a.assign(D=0.0, E=-1.0), m).empty


def test_training_needs_both_labels():
    a = sample().assign(
        net=0.1,
        stress_net=0.1,
        known=["02", "03", None, "02", "02"],
        seen=["02", "02", "02", "03", None],
    )
    assert training(a, "03").ts_code.tolist() == ["a"]


def test_unfilled_vs_missing_data():
    from types import SimpleNamespace

    alloc = Budget({}, {"01": 1}, {}, {})
    k = ("a", "01")
    market = {k: Bar(10, 1, 10, 8, 0, 0, 0, 0)}
    assert outcome("a", ["01"], market, {}, {}, alloc, Policy()) == (None, None)
    assert outcome(
        "a", ["01"], market, {k: {35: SimpleNamespace(close=10)}}, {}, alloc, Policy()
    ) == (0.0, "01")
