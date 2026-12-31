import sys, hashlib, json
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dragon_fill import cap, sweep, COST, match
from dragon_sim import replay
from dragon_account import Tick, Bar, Budget, STRICT
from dragon_accept import distribution, lottery
from dragon_dev import choose

D = ROOT / "docs/leg1-dragon-v1"


def tick(p=10.0, v=1000000.0):
    return Tick(p, p, p, p * v, v)


def test_sweep_high_exceeds_limit():
    b = {32: tick(), 33: Tick(10.6, 10.0, 10.4, 10050000.0, 1000000.0)}
    assert not match(b, 33, 100, 1010, True, COST[0])[0]
    n, val, detail = sweep(b, 32, 100, 1010, 11.0, COST[0])
    assert n == 100 and 1005 < val <= 1010 and detail[0][0] == 33
    assert cap(10, 11) == 1030 and cap(10.99, 11) == 1099


def test_no_queue_or_resurrection():
    for b in [{32: tick(11), 33: tick()}, {32: tick(), 33: tick(11)}]:
        assert not sweep(b, 32, 100, 1030, 11, COST[0])[0]
    for b in [
        {32: tick(), 33: tick(11), 34: tick()},
        {32: tick(), 33: tick(), 34: tick(11), 35: tick()},
    ]:
        assert not sweep(b, 32, 100, 1030, 11, COST[1])[0]
    n, v, detail = sweep(
        {32: tick(), 33: tick(), 34: tick(10, 199999)}, 32, 500, 1030, 11, COST[1]
    )
    assert n == 100 and v == pytest.approx(1003) and detail[0][0] == 34


@pytest.mark.parametrize("streak", [0, 7, 23])
def test_sell_first_morning_after_break(streak):
    days = [f"{i:02}" for i in range(streak + 2)]
    market = {
        ("x", d): Bar(11 if i < streak else 10, 1, 11, 9, 0, 0, 0, 0)
        for i, d in enumerate(days)
    }
    paths = {("x", d): {t: tick() for t in range(31, 42)} for d in days}
    first = {("x", "00"): 32}
    nav, o = replay(
        days,
        market,
        paths,
        {"00": ["x"]},
        {},
        {},
        COST[0],
        "sealed",
        True,
        overlay=Budget({}, dict.fromkeys(days, 0.5), {}, {}, trim=False),
        entry_times=first,
        cache_horizon=len(days),
        window_rules=STRICT,
        independent=first,
        sweep_keys=first,
        exit_clock=lambda *a: 31,
    )
    assert len(o) == 2 and o[-1]["day"] == days[-1] and o[-1]["first"] == 31
    assert o[0]["qty"] == o[1]["qty"] and not nav[-1]["positions"]


def test_locked_and_asof():
    lock = json.loads((D / "lock.json").read_text())
    assert lock["winner"] == choose(pd.read_csv(D / "dev.csv")) == "dragon_ml"
    assert lock["clock"] == 32
    for k, v in lock["hashes"].items():
        if k.endswith(".py"):
            assert (
                hashlib.sha256(
                    (ROOT / "scripts" / k).read_text(encoding="utf-8-sig").encode()
                ).hexdigest()
                == v
            )
    f = pd.read_csv(D / "fourth.csv")
    assert f.fourth.between(20221010, 20250630).all() and len(f) == 842
    g = pd.read_csv(D / "events.csv")
    assert g.dt.between(20221010, 20250630).all() and g.dt.lt(g.fourth).all()
    folds = pd.read_csv(D / "folds.csv")
    assert folds["last"].lt(folds.cut).all()


def test_random_unit():
    x = pd.DataFrame(dict(dt=["a", "a", "b"], ts_code=["1", "2", "3"]))
    a = list(lottery(x))
    assert len(a) == 500 and a == list(lottery(x))
    assert all([r.dt for r in y] == ["a", "b"] for y in a)
    assert distribution(pd.Series([1, 2, 3]), 2)["p"] == 0.75


def test_six_expanding_folds():
    x = pd.read_csv(D / "test-folds.csv")
    assert len(x) == 6 and (x["last"] < x.cut).all() and x["first"].min() == 20221010
    assert x.n.is_monotonic_increasing


def test_summary_and_costs():
    a = pd.read_csv(D / "audit.csv")
    c = pd.read_csv(D / "captures.csv")
    t = pd.read_csv(D / "trades.csv")
    assert len(a) == 20 and not a.open_end.any() and not a.stale.any()
    n = a[(a.start == 20250701) & (a.order == "no1")].sort_values("stress")
    assert n.ret.tolist() == pytest.approx([0.6298131336657904, 0.4137899174743036])
    for row in a.itertuples():

        def subset(x):
            return x[
                (x.start == row.start)
                & (x.order == row.order)
                & (x.legacy == row.legacy)
                & (x.stress == row.stress)
            ]

        g = subset(c)
        assert len(g) == row.hit3 + row.hit4
        assert (g.streak == g.prior + g.held_boards).all()
        q = subset(t)
        assert len(q) == row.fills == row.closed
        assert q.pnl.sum() == pytest.approx(row.pnl1)
        assert (q["exit"] > q.entry).all()
        assert (q.first_fill >= 33 + int(row.stress)).all()


def test_monte_carlo_and_grid():
    d = pd.read_csv(D / "draws.csv", float_precision="round_trip")
    stats = pd.read_csv(D / "stats.csv", float_precision="round_trip")
    g = pd.read_csv(D / "grid.csv")
    assert len(d) == 4000 and len(stats) == 8 and len(g) == 36
    for r in stats.itertuples():
        a = d[(d.pool == r.pool) & (d.start == r.start) & (d.stress == r.stress)]
        assert len(a) == a.draw.nunique() == 500
        for k, v in distribution(a.ret, r.ret).items():
            assert getattr(r, k) == pytest.approx(v)
        assert g[
            (g.start == r.start)
            & (g.stress == r.stress)
            & (g.t == 32)
            & (g["shift"] == 0)
        ].ret.item() == pytest.approx(r.ret)
