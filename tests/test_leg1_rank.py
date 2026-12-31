import pandas as pd
import pytest
from dh.free_v4.rank import training, variant, evaluate


def test_grouping_cut_and_uninformative_days():
    z = pd.DataFrame(
        dict(
            dt=["02", "01", "01", "01", "02", "03", "03"],
            ts_code=list("babcdef"),
            date_day5=["04", "04", "04", "05", "04", "04", "04"],
            y_day5=[0.2, 0.1, -0.03, 0.2, -0.09, 0.01, 0.02],
        )
    )
    t = training(z, "05")
    assert t.dt.tolist() == ["01", "01", "02", "02"]
    assert t.grade.tolist() == [4, 1, 4, 0]
    assert t.age.tolist() == [1, 1, 0, 0]


def test_reordering_preserves_gate_even_for_top_ranked_rejection():
    b = pd.DataFrame(
        dict(
            dt=["a"] * 3 + ["b"] * 2,
            ts_code=list("cabba"),
            p_prior=[0.002, 0.03, 0.04, 0.04, 0.03],
        )
    )
    s = pd.Series([4, 2, 3, 1, 1])
    a = variant(b, s)
    assert a.p_prior.tolist() == [0, 1, 2, 1, 2]
    assert variant(b, s, True, False).p_prior.tolist() == [0, 0, 0.04, 0, 0.03]
    assert variant(b, s, True).p_prior.tolist() == [0, 0, 2, 0, 2]


def test_ndcg_and_top_five_ignore_unresolved_rows():
    x = pd.DataFrame(
        dict(
            dt=["a"] * 7,
            ts_code=list("abcdefg"),
            y_day5=[-0.1, -0.02, 0.01, 0.07, 0.12, 0.14, None],
            pred=range(7),
        )
    )
    q = evaluate(x, "pred")
    assert q["ndcg5"] == pytest.approx(1)
    assert q["top5_mean"] == pytest.approx(0.064)
