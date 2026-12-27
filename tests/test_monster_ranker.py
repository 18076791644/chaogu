"""Tests for Three-Track Low-Position Monster Reranker."""

import pandas as pd
from dh.research import monster_ranker as mr


def test_monster_ranker_summary_and_preds():
    assert mr.PRED_PATH.exists()
    summary = pd.read_csv(mr.OUT / "summary.csv").set_index("track")
    assert summary.loc["T1_Relay_1to2", "top3_hit"] > 0.25
    assert summary.loc["T3_Hot_Core", "top3_hit"] > 0.35
    assert summary.loc["T2_Washout_NRev", "auc"] > 0.72


def test_0940_selection_cannot_depend_on_0941_execution():
    raw = pd.read_parquet(mr.POOL_PATH).head(500)
    yes = mr.engineer_features(raw.assign(buyable41=True))
    no = mr.engineer_features(raw.assign(buyable41=False))
    assert len(yes)
    pd.testing.assert_frame_equal(yes[mr.FEATURES], no[mr.FEATURES])
    for name, mask in mr.track_masks(yes).items():
        pd.testing.assert_series_equal(mask, mr.track_masks(no)[name])
