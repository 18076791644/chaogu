"""Tests for V13 L2 call-auction enhanced walk-forward pipeline."""

import pandas as pd
import numpy as np
from dh.research import leader_v13 as v13


def test_l2_auction_rank_cross_sectional():
    df = pd.DataFrame(
        {
            "dt": ["20250701", "20250701", "20250702", "20250702"],
            "auc_imb_925": [0.5, -0.2, np.nan, 0.3],
            "auc_vol_growth": [2.0, 0.1, np.nan, 1.0],
            "auc_cancel_drop": [0.0, 0.05, np.nan, 0.01],
        }
    )
    scores = v13.l2_auction_rank(df)
    assert len(scores) == 4
    assert scores.iloc[0] > scores.iloc[1]
    assert np.isclose(scores.iloc[2], 0.5)


def test_v13_artifacts_and_no_leakage():
    tr = pd.read_parquet(v13.OUT / "training.parquet")
    assert (tr["prev"] < tr["dt"]).all()
    folds = pd.read_csv(v13.OUT / "folds.csv", dtype={"start": str, "last": str})
    assert (folds["last"] < folds["start"]).all()
    res = pd.read_csv(v13.OUT / "results.csv", index_col=0)
    assert abs(res.loc["v12_ref", "ret"] - 0.6826) < 0.001
    assert "v13_l2_20" in res.index and res.loc["v13_l2_20", "ret"] > 0
