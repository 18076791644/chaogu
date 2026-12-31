import pandas as pd
import pytest
from dh.free_v4.heads import TOUCH, NEW, aligned, choose, make_labels, replace


def test_label_availability_and_boundaries():
    z = pd.DataFrame(
        dict(
            seal=[1, 0, 0],
            day_high=[10, 10, 9],
            up_limit=[10] * 3,
            premium=[0.01, -0.03, None],
        )
    )
    a = make_labels(z)
    assert a.failed[:2].tolist() == [0, 1]
    assert a.higher[:2].tolist() == [1, 0]
    assert a.lower[:2].tolist() == [0, 1]
    assert a.loc[2, ["higher", "lower", "failed"]].isna().all()


@pytest.mark.parametrize("name,head", list({**TOUCH, **NEW}.items()))
def test_isolate_one_head(name, head):
    x = pd.DataFrame(
        [dict(p_prior=0.01, p_seal=0.2, p_break=0.3, p_premium=0.02, ref_break=0.4)]
    )
    aux = pd.DataFrame(
        [
            dict(
                failed_ref=0.4,
                failed_pred=0.25,
                higher_pred=0.5,
                higher_ref=0.4,
                lower_pred=0.05,
                lower_ref=0.1,
            )
        ]
    )
    out = replace(name, x, x * 2, x * 3, aux)
    assert x.columns[(x != out).any()].tolist() == ["p_" + head]
    if name == "mix":
        assert out.p_prior.iloc[0] == pytest.approx(0.015)
    if name == "gap":
        assert out.p_premium.iloc[0] == pytest.approx(0.0245)


def test_key_alignment_and_missing_rows():
    keys = pd.DataFrame(dict(ts_code=["x", "y"], dt=["a", "a"]))
    s = keys.assign(p_prior=[1, 2])
    pd.testing.assert_frame_equal(aligned(keys, s.iloc[::-1]), s)
    with pytest.raises(ValueError):
        aligned(keys, s.iloc[:1])


def test_choose_floor_and_coverage():
    df = pd.DataFrame(
        [
            dict(name=k, case=c, closed=n, without_best=y, ret=0.1, dd=-0.1)
            for k, n, v in [("a", 2, [9, 9]), ("b", 3, [5, 1]), ("c", 4, [2, 2])]
            for c, y in zip(("normal", "stress"), v)
        ]
    )
    assert choose(df, ["a", "b", "c"]) == "c"
    with pytest.raises(ValueError):
        choose(df.iloc[:-1], ["a", "b", "c"])
