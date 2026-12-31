import pandas as pd
from scripts.leg2_placebo import compare, draws, ranked


def test_seeded_one_draw_per_day():
    p = pd.DataFrame(dict(dt=["a", "a", "b"], ts_code=["aa", "ab", "ba"]))
    a = [tuple(y.ts_code) for y in draws(p)]
    assert len(a) == 500 and a == [tuple(y.ts_code) for y in draws(p)]
    assert set(a) == {("aa", "ba"), ("ab", "ba")}


def test_no_replacement_after_veto():
    p = pd.DataFrame(
        dict(
            dt=["a", "a", "b"],
            ts_code=["ab", "aa", "ba"],
            total=[1, 1, 1],
            ok=[True, False, True],
        )
    )
    first = ranked(p, "total", 1)
    assert list(first[first.ok].ts_code) == ["ba"]
    assert list(ranked(p, "total", 2).ts_code) == ["ab"]
    assert ranked(p, "total", 3).empty


def test_upper_tail_includes_ties_and_finite_sample_correction():
    s = compare([1, 2, 2, 3], 2)
    assert s["ge"] == 3 and s["p"] == 0.8 and s["percentile"] == 25
    assert compare([0] * 500, 1)["p"] == 1 / 501


def test_published_distributions():
    from pathlib import Path
    import pytest

    docs = Path(__file__).resolve().parents[1] / "docs"
    x = pd.read_csv(docs / "leg2-all.csv")
    assert not x.open_end.any() and x.unrealized.abs().max() < 1e-6
    for row in pd.read_csv(docs / "leg2-stats.csv").itertuples():
        g = x[(x.account == row.account) & (x.case == row.case)]
        a = g.loc[g.tag.str.startswith("mc"), "ret"]
        assert len(a) == 500
        for k, v in compare(a, g.loc[g.tag == row.tag, "ret"].item()).items():
            assert v == pytest.approx(getattr(row, k))
    timing = pd.read_csv(docs / "leg2-timing.csv")
    for r in timing[timing.minute == 35].itertuples():
        assert r.ret == pytest.approx(
            x.query("account=='leg2' and case==@r.case and tag=='rank1'").ret.item()
        )
