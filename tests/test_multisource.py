from pathlib import Path
import sys
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dh.research.multisource import (
    FACTORS,
    GROUPS,
    expanding,
    scores,
    defense,
    block_delta,
    Adaptive,
)


def test_neutral_missing_and_forbid_today():
    x = pd.DataFrame({k: [np.nan] for cols in GROUPS.values() for k in cols})
    x["prev"] = "20250101"
    x["dt"] = "20250102"
    assert scores(x)[FACTORS].eq(0.5).all().all()
    with pytest.raises(ValueError):
        scores(x.assign(prev=x.dt))


def test_embargo_and_future_labels():
    days = pd.bdate_range("2025-01-01", periods=120).strftime("%Y%m%d").tolist()
    x = pd.DataFrame(
        dict(
            dt=np.repeat(days[:-1], 2),
            end=np.repeat(days[1:], 2),
            y=np.tile([0.01, -0.01], 119),
        )
    )
    for k in FACTORS:
        x[k] = np.tile([0.8, 0.2], 119)
    a, folds = expanding(x, days)
    assert folds.iloc[-1].latest < folds.iloc[-1].cutoff
    assert a.max() > 0
    x.loc[x.end >= folds.iloc[-1].cutoff, "y"] *= -1
    pd.testing.assert_series_equal(a, expanding(x, days)[0])


def test_defense_previous_only_and_reset():
    days = pd.bdate_range("2025-01-01", periods=27).strftime("%Y%m%d")
    close = pd.DataFrame({"a": np.arange(27, 0, -1)}, index=days)
    mood = pd.Series(1.0, index=days)
    mood.iloc[20] = 0.1
    got = defense(dict.fromkeys(days, "a"), close, mood, 0.3)
    assert got[days[20]] == "a" and got[days[21]] is None and got[days[-1]] == "a"


def test_paired():
    a = pd.Series([50000.0, 51000.0, 49999.0])
    assert np.all(block_delta(a, a) == 0)
    with pytest.raises(ValueError):
        block_delta(a, a[::-1])


def test_adaptive_only_cuts_weak():
    o = Adaptive(
        {}, {}, {}, moods={"d": 0.2}, extra=frozenset({("d", "a")}), budget=0.2
    )
    assert o.weight("a", "d", 0) == 0.1
    assert o.weight(o.funds[0], "d", 0) == 0.2
    assert o.weight(o.funds[0], "e", 0) == 0.4
