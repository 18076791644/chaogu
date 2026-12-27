"""Tests for V14 point-in-time minefield veto and cyq_chips support."""

import pandas as pd
from dh.research import leader_v14 as v14


def test_minefield_mask():
    df = pd.DataFrame(
        {
            "in_alert": [0, 1, 0, 0, 0],
            "recent_high_shock": [0, 0, 0, 0, 0],
            "unlock_14d_ratio": [0.0, 0.0, 2.5, 0.0, 0.0],
            "recent_reduce": [0, 0, 0, 1, 0],
            "block_min_disc": [0.0, 0.0, 0.0, 0.0, -0.06],
        }
    )
    mask = v14.minefield_mask(df)
    assert mask.tolist() == [True, False, False, False, False]


def test_v14_results_exist():
    res = pd.read_csv(v14.OUT / "results.csv", index_col=0)
    assert abs(res.loc["v12_ref", "ret"] - 0.6826) < 0.001
    assert "v14_veto_chip_35_25" in res.index
    assert res.loc["v14_veto_chip_35_25", "ret"] > 0
