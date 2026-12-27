"""Tests for V15 29-month cross-cycle validator and fast regime score."""

import pandas as pd
from dh.research import leader_v15 as v15


def test_fast_regime_score_bounds():
    df = pd.DataFrame(
        {
            "dt": ["20250701", "20250702"],
            "seal_5d": [0.75, 0.50],
            "n_dn_5d": [5.0, 30.0],
            "dd_from_20h": [-0.01, -0.05],
            "us_ret": [0.5, -1.2],
            "hsi_ret": [0.8, -0.9],
        }
    )
    out = v15.fast_regime_score(df)
    assert out["reg_score"].tolist() == [5, 0]
    assert out["gate_5of5"].tolist() == [True, False]
    assert out["gate_seal_dd_us"].tolist() == [True, False]


def test_v15_cross_cycle_artifacts():
    cc = pd.read_csv(v15.OUT / "cross_cycle_29m.csv").set_index("gate")
    assert cc.loc["v15_fast_5of5", "y1_ret"] > 0
    assert cc.loc["v15_fast_5of5", "y2_ret"] > 0
    assert abs(cc.loc["v15_fast_5of5", "dd_all"]) < abs(cc.loc["old_bull (MA20>MA60)", "dd_all"])
