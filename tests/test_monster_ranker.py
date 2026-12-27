"""Tests for Three-Track Low-Position Monster Reranker."""

import pandas as pd
from dh.research import monster_ranker as mr


def test_monster_ranker_summary_and_preds():
    assert mr.PRED_PATH.exists()
    summary = pd.read_csv(mr.OUT / "summary.csv").set_index("track")
    assert summary.loc["T1_Relay_1to2", "top3_hit"] > 0.25
    assert summary.loc["T3_Hot_Core", "top3_hit"] > 0.35
    assert summary.loc["T2_Washout_NRev", "auc"] > 0.72
