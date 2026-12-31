from pathlib import Path
import ast, hashlib, json, re, sys
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import low_book as book
from low_finish import omit_keys
from low_accept import random_plans, verdict
from low_engine import STRICT

D = ROOT / "docs/leg1-low-v1"


def test_lock():
    x = json.loads((D / "lock.json").read_text())
    assert x["rules"] == book.RULES
    for f in book.FILES:
        s = (ROOT / "scripts" / (f + ".py")).read_text(encoding="utf-8-sig")
        assert hashlib.sha256(s.encode()).hexdigest() == x["hashes"][f]
    for f in ["dev.csv", "timing_dev.csv", "coverage.csv"]:
        assert hashlib.sha256((D / f).read_bytes()).hexdigest() == x["hashes"][f]
    assert book.select_winner(pd.read_csv(D / "dev.csv")) == (x["winner"], True)
    assert STRICT.release_rejections and STRICT.reserve_cash


def test_inputs():
    deny = r"(?i)(derived|cyq_|moneyflow|limit_list_d|index_member_all|limit_cpt|auction|margin|adj_factor|ths_hot|dc_hot|leg1_r[1-9]|l2\.parquet|hf_|kpl_|stk_alert|fina_indicator|G75P)"
    for k in book.FILES + ["low_finish", "reproduce_low"]:
        tree = ast.parse(
            (ROOT / "scripts" / (k + ".py")).read_text(encoding="utf-8-sig")
        )
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                assert not (n.module or "").startswith(
                    ("dh.data", "dh.research", "dh.paid")
                )
            if (
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and not n.value.startswith("(?i)")
            ):
                assert not re.search(deny, n.value), k


def test_boundary():
    a = pd.DataFrame(
        dict(
            dt=["20250601"] * 4,
            settled=["20250630", "20250701", "20250702", None],
            y=[0, 1, 2, 3],
        )
    )
    assert list(book.mature(a, "20250701").y) == [0]
    f = pd.read_csv(D / "folds.csv")
    assert (f.latest < f.cut).all() and (f["first"] < 20240801).all()


def test_book_rules(monkeypatch):
    x = pd.DataFrame({k: [0.03] * 6 for k in book.FEATURES})
    x = x.assign(
        dt="20250703",
        ts_code=list("abcdef"),
        minute=45,
        first_touch=25,
        gap=-0.01,
        breakout=True,
        vr=[1.2, 4.6, 2, 2, 2, 2],
        float_mv=[1e9, 1e9, 1e10, 1e9, 1e9, 1e9],
        pre_close=10,
        minred=[11, 11, 11, 10, 11, 11],
        edge45=[1, 1, 1, 1, -0.1, 0.1],
        bad=False,
        trap=False,
    )
    monkeypatch.setattr(pd, "read_parquet", lambda path: x.copy())
    assert list(book.candidates(False, 45, strict=True).ts_code) == ["f"]
    assert book.candidates(False, 35, strict=True).empty


def test_deferred_sale():
    orders = [
        dict(leg=1, side="sell", code="a", entry="d", status="defer"),
        dict(leg=1, side="sell", code="a", entry="d", qty=100, pnl=-1),
        dict(leg=1, side="sell", code="b", entry="d", qty=100, pnl=2),
    ]
    assert omit_keys(orders, 3) == {("b", "d")}


def test_same_draws():
    p = pd.DataFrame(dict(dt=["a", "a", "b"], ts_code=["x", "y", "z"]))
    a = list(random_plans(p))
    assert len(a) == 500 and a == list(random_plans(p))
    assert all([r.dt for r in day] == ["a", "b"] for day in a)


def test_controls():
    x = pd.read_csv(D / "audit.csv")
    assert (x["omit"] == x.removed).all()
    assert not x.open_end.any() and not x.stale.any()
    n = x[(x.period == "full") & (x.order == "no1")].sort_values("stress")
    np.testing.assert_allclose(n.ret, [0.6298131336657904, 0.4137899174743036])
    grid = pd.read_csv(D / "grid.csv")
    stats = pd.read_csv(D / "stats.csv", float_precision="round_trip")
    draws = pd.read_csv(D / "draws.csv", float_precision="round_trip")
    assert len(grid) == 18 and len(draws) == 1000
    for r in stats.itertuples():
        a = draws[draws.stress == r.stress]
        assert len(a) == a.draw.nunique() == 500
        for k, v in book.compare(a.ret, r.ret).items():
            assert getattr(r, k) == pytest.approx(v)
        assert grid[
            (grid.t == 35) & (grid.lo == 0.01) & (grid.stress == r.stress)
        ].ret.item() == pytest.approx(r.ret)
    assert verdict(x, grid, stats, True) == json.loads((D / "verdict.json").read_text())
