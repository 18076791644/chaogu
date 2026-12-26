import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from dh.research.selection import training, plans, strength_filter, FEATURES


def test_unsettled_labels():
    x = pd.DataFrame(
        dict(
            dt=["20251211"] * 4,
            known=["20251231", "20260101", None, "20251230"],
            net=[1, 2, 3, None],
        )
    )
    assert training(x, "net", "known", "20260101").index.tolist() == [0]
    assert not set(FEATURES) & {
        "net",
        "promoted",
        "damage",
        "final_px",
        "sealed",
        "touch",
        "high",
        "low",
        "known",
        "next_open",
    }


def test_price_boundary_and_original_priority():
    x = pd.DataFrame(
        dict(dt=["d"] * 3, ts_code=["a", "b", "c"], gain=[0.0699, 0.07 - 1e-15, 0.09])
    )
    assert strength_filter(x, {"d": ["c", "a", "b", "e"]}) == {"d": ["c", "b"]}


def test_keep_unfilled_candidates_and_rank_ties():
    x = pd.DataFrame(
        dict(
            dt=["d"] * 3,
            ts_code=["c", "b", "a"],
            p_net=[-1, 0.1, 0.1],
            net=[1, 0.2, None],
            p_promoted=[0.2, 0.1, 0.2],
            avg_promoted=0.15,
            p_damage=0.01,
            avg_damage=0.02,
        )
    )
    picks = dict(plans(x))
    assert picks["net1"] == {"d": ["a"]}
    assert picks["both3"] == {"d": ["a"]}
    assert dict(plans(x.drop(columns=["net"]))) == picks
