from pathlib import Path
import pandas as pd
import pytest
from scripts.leg1_placebo import N, MODES, sampler, compare, calendar_draws, TARGET


def test_sampling():
    x = pd.DataFrame(
        dict(
            dt=["a"] * 6 + ["b"] * 6,
            ts_code=list("abcdef") * 2,
            pass_gain=[False, True, True, True, True, True] * 2,
            priority=[True] * 12,
            sealed=[False, True, False, True, False, True] * 2,
        )
    )
    p = x.iloc[[1, 2, 8]].reset_index(drop=True)
    for m in MODES:
        a = sampler(x, p, m)
        b = sampler(x, p, m)
        for _ in range(8):
            y = next(a)
            pd.testing.assert_frame_equal(y, next(b))
            assert not y.duplicated(["dt", "ts_code"]).any()
            if m != "priority":
                assert list(y.dt) == list(p.dt)
            else:
                assert y.groupby("dt").size().between(4, 5).all()
            if m != "raw":
                assert y.pass_gain.all()
            if m == "matched":
                assert list(y.sealed) == list(p.sealed)


def test_calendar_quota():
    raw = pd.DataFrame(dict(dt=list(range(364)) * 5))
    picks = raw.iloc[[0, 364, 1]]
    y = next(calendar_draws(raw, picks))
    assert sorted(y.dt.value_counts()) == [1, 2] and y.index.is_unique
    assert not y.dt.isin([0, 1]).all()


def test_archived_results():
    folder = Path(__file__).resolve().parents[1] / "docs"
    x = pd.read_csv(folder / "leg1-placebo-draws.csv", float_precision="round_trip")
    stats = pd.read_csv(folder / "leg1-placebo-stats.csv")
    assert len(stats) == 30 and len(x) == 15006
    assert (x.loc[x["mode"] != "priority", "signals"] == 179).all()
    assert (x.loc[x["mode"] == "matched", "unsealed"] == 36).all()
    for r in stats.itertuples():
        a = x[(x.account == r.account) & (x.case == r.case) & (x["mode"] == r.mode)]
        assert len(a) == N and a.draw.nunique() == N
        for k, v in compare(a.ret, TARGET[r.account][r.case == "stress"]).items():
            assert getattr(r, k) == pytest.approx(v)
