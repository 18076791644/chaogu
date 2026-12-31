import pandas as pd
import pytest
from dh.free_v4.ablation import choose, concentration, add_touch, EXTRAS, FAMILIES


def test_touch_uses_previous_day_only():
    z = pd.DataFrame([["a", "02", "01"]], columns=["ts_code", "dt", "prev"])
    h = pd.DataFrame(
        [["a", "01", 7], ["a", "02", 9]], columns=["ts_code", "prev", "first_touch"]
    )
    assert add_touch(z, h).first_touch.tolist() == [7]
    with pytest.raises(ValueError):
        add_touch(z.assign(prev="02"), h)


def test_aggregate_partial_sales_before_removing_winner():
    t = pd.DataFrame(
        [
            [1, "sell", 1, "a", 6],
            [1, "sell", 1, "a", 7],
            [1, "sell", 2, "a", -4],
            [2, "sell", 3, "b", 15],
        ],
        columns=["leg", "side", "entry", "code", "pnl"],
    )
    assert concentration(t) == dict(closed=2, wins=1, best=13, without_best=-4)
    assert concentration(t[t.pnl < 0])["without_best"] == -4


def test_selection_uses_weaker_case_and_minimum_count():
    rows = []
    for f in FAMILIES:
        for m in EXTRAS:
            for i in (0, 1):
                rows.append(
                    dict(
                        name=f"run_{f}_{m}",
                        closed=2 if m == "plain" else 3,
                        without_best=dict(plain=20, chips=30, touch=4, both=[8, 1][i])[
                            m
                        ],
                        ret=0.1,
                    )
                )
    assert choose(pd.DataFrame(rows)) == {f + "_touch": "touch" for f in FAMILIES}
