from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dh.research.active_rotation import Allocation, gate, trend_flags, select


def test_only_previous_close_and_missing_gate():
    x = pd.Series(range(1, 101), dtype=float)
    plan = pd.DataFrame(dict(prev=[98, 101], dt=[99, 102]))
    flags = trend_flags(x)
    assert gate(plan, flags).dt.tolist() == [99]
    x.iloc[-1] = 0
    assert gate(plan, trend_flags(x)).dt.tolist() == [99]
    with pytest.raises(ValueError):
        gate(plan.assign(prev=plan.dt), flags)


def test_extra_budget_is_specific_to_order():
    a = Allocation({}, {}, {}, extra=frozenset({("d", "a")}), fund_weight=0.6)
    assert a.weight("a", "d", 0) == 0.15
    assert a.weight("a", "e", 0) == 0.2
    assert a.weight(a.funds[0], "d", 0) == 0.6


def test_surge_rank_and_threshold():
    frame = pd.DataFrame(
        dict(
            ts_code=["B", "A", "C", "D"],
            dt="d",
            heat=0.9,
            gain=0.02,
            trend=True,
            bounce=[0.015, 0.015, 0.009, 0.02],
            change5=0.02,
            relative=[0.01, 0.01, 0.01, -0.01],
            leader=[0.8, 0.8, 0.9, 1.0],
        )
    )
    assert select(frame, "surge").ts_code.tolist() == ["A"]
    assert select(frame, "surge", bounce=0.008).ts_code.tolist() == ["C"]
