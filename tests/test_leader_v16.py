"""Tests for V16 non-destructive extra-leg brake and MACD regime helper."""

from dh.research import leader_v16 as v16


def test_extra_brake_leaves_base_untouched():
    b = v16.ExtraBrake(
        roles={},
        breadth={},
        targets={},
        extra=frozenset({("20250701", "000001.SZ")}),
        budget=0.35,
        late=frozenset(),
        portion=0.25,
        scales={"20250701": 0.5},
        thr1=-0.07,
        thr2=-0.11,
    )
    # extra leg gets scaled by 0.5 (scales) * 0.5 (dd <= -0.07) = 0.25x
    assert abs(b.weight("000001.SZ", "20250701", -0.08) - 0.35 * 0.25) < 1e-9
    # base leg (not in extra) is NEVER multiplied by ExtraBrake scales
    base_w_normal = b.weight("600000.SH", "20250701", 0.0)
    base_w_dd = b.weight("600000.SH", "20250701", -0.08)
    assert base_w_normal == base_w_dd
