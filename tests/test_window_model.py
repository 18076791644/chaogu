import pandas as pd
import pytest
from dh.live import window_model as m


def test_features_are_asof():
    x = pd.DataFrame(
        dict(
            ts_code=["600743.SH", "600000.SH"],
            trade_date="20260408",
            price=10.3,
            open=10.0,
            prev_close=10.0,
            limit_up=11.0,
            p935=10.2,
            st=False,
        )
    )
    f = m.features(x)
    assert len(f) == 2
    pd.testing.assert_frame_equal(f, m.features(x.assign(close=11.0, future_loss=1)))
    assert m.features(x.assign(p935=None)).empty
    assert m.features(x.assign(st=True)).empty
    with pytest.raises(ValueError):
        m.features(pd.concat([x, x]))


def test_tie_order():
    class Constant:
        def predict(self, x):
            return [0.01] * len(x)

    models = {k: Constant() for k in m.HEADS}
    x = pd.DataFrame(
        dict(
            ts_code=["600743.SH", "600001.SH", "600000.SH"],
            trade_date="20260408",
            price=10.3,
            open=10.0,
            prev_close=10.0,
            limit_up=11.0,
            p935=10.2,
            st=False,
        )
    )
    assert list(m.select(m.score(x, models)).ts_code) == ["600000.SH", "600001.SH"]
