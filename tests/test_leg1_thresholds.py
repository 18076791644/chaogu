import pandas as pd
from dh.free_v4 import thresholds as th


def test_rule_scope_and_boundaries(monkeypatch):
    a = pd.DataFrame(
        dict(
            ts_code=list("abcd"),
            dt=["d"] * 4,
            p_prior=[0.003, 0.002, 0.003, 0.003],
            p_premium=[0.001, 0.003, 0, 0.003],
            gain=[0.075] * 4,
        )
    )

    def plans(x, *args, gain, **kw):
        assert gain == 0.075
        return pd.concat(
            [
                x[th.KEY].assign(decision=0),
                pd.DataFrame(dict(ts_code=["e", "f"], dt=["d"] * 2, decision=[35, 60])),
            ]
        )

    monkeypatch.setattr(th, "plans", plans)
    monkeypatch.setattr(th, "veto", lambda p, *args: p)
    ctx = pd.DataFrame(
        dict(
            ts_code=list("abcdef"),
            dt=["d"] * 6,
            trap=[True, False, False, False, True, True],
        )
    )

    def result(t):
        return th.policy(
            ("frozen", (75, 0, t, 2)), a, None, None, None, None, None, ctx
        ).ts_code.tolist()

    assert result(True) == ["d"]
    assert result(False) == ["a", "d"]


def test_floor_vs_benchmark_and_minimum():
    rows = [
        dict(name=k, case=c, ret=v, closed=n, without_best=1, dd=-0.05)
        for k, n, r in [
            (th.tag(th.BASELINE), 6, [0.4, 0.2]),
            ("a", 4, [0.5, 0.19]),
            ("b", 5, [0.41, 0.22]),
            ("c", 2, [0.7, 0.6]),
        ]
        for c, v in zip(["normal", "stress"], r)
    ]
    assert th.choose(pd.DataFrame(rows)) == "b"
    assert len({th.tag(x) for x in th.GRID}) == 36
