"""Isolation guard and a full archived quote replay (explicitly enabled for large fixtures)."""

import ast
import os
from pathlib import Path
import re
import pytest


def test_isolated():
    root = Path(__file__).resolve().parents[1] / "src/dh/free_hold"
    deny = r"data[/\\]+derived|derived_dir|entry_eval|observe\.parquet|training\.parquet|pred\.parquet|market\.parquet|breadth20_plan|limit_events|pool\.parquet|cyq_|moneyflow|kpl_|limit_cpt_list|ths_hot|dc_hot|hm_detail|margin|fina_indicator|income|balancesheet|cashflow|forecast\w*\s*\.parquet|stk_holder|anns_d|stk_alert|stk_high_shock|share_float|block_trade|auction|adj_factor|context\.py"
    files = list(root.glob("*.py"))
    assert len(files) >= 8
    for file in files:
        src = file.read_text(encoding="utf8").replace(chr(92), "/")
        assert not re.search(deny, src, re.I), file
        for node in ast.walk(ast.parse(src)):
            if (
                isinstance(node, ast.ImportFrom)
                and not node.level
                and (node.module or "").startswith("dh.")
            ):
                assert node.module in (
                    "dh.sim.account",
                    "dh.sim.minute_fills",
                    "dh.live.quotes",
                    "dh.live.free_daily",
                )
            if isinstance(node, ast.Import):
                assert not any(alias.name.startswith("dh.") for alias in node.names)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in ("eval", "exec", "__import__", "compile")


@pytest.mark.parametrize(
    "day,em,clock",
    [
        ("20250701", True, 35),
        ("20250701", True, 60),
        ("20250804", True, 60),
        ("20260624", True, 60),
        ("20260923", True, 60),
        ("20250701", False, 60),
        ("20250804", False, 60),
        ("20260624", False, 60),
    ],
)
def test_quote_equivalence(day, em, clock):
    from dh.free_hold.verify import check

    root = Path(os.environ.get("DH_HOLD_OUT", "../audit_free/hold_free"))
    if not (root / "raw.parquet").exists():
        if "DH_HOLD_OUT" in os.environ:
            pytest.fail("missing explicit rebuild directory")
        pytest.skip("full E drive raw reconstruction required")
    print(check(root, day, em, clock))


def test_folds_and_account():
    import pandas as pd
    import numpy as np

    root = Path(os.environ.get("DH_HOLD_OUT", "../audit_free/hold_free"))
    if not (root / "raw.parquet").exists():
        if "DH_HOLD_OUT" in os.environ:
            pytest.fail("missing explicit rebuild directory")
        pytest.skip("requires raw reconstruction")
    for k in ("em", "qq", "breakout", "breakout_neutral"):
        z = pd.read_csv(root / k / "folds.csv")
        assert (z["last"] < z.cut).all()
        assert len(z) == (18 if k.startswith("breakout") else 90)
    for k in (
        "em",
        "qq",
        "em_scope",
        "qq_scope",
        "neutral",
        "qq_learned",
        "em_learned",
    ):
        stats = pd.read_csv(root / k / "summary.csv").set_index("case")
        for case, r in stats.iterrows():
            v = pd.read_csv(root / k / f"{case}_nav.csv")
            assert len(v) == (238 if case == "restart2026" else 364)
            assert v.positions.max() <= 5 and v.cash.min() >= -1e-6 and v.day.is_unique
            assert np.isclose(
                r.pnl1 + r.pnl2 + r.pnl3 + r.unrealized, v.equity.iloc[-1] - 50000
            )
            assert np.isclose(r.ret, v.equity.iloc[-1] / 50000 - 1)
            t = pd.read_csv(root / k / f"{case}_orders.csv")
            assert np.isclose(t.fee.sum(), r.fees)
            assert (
                t.loc[t.side == "sell", "entry"] < t.loc[t.side == "sell", "day"]
            ).all()
        if "cap5" in stats.index:
            for case in ["cap5", "gain0.07", "wide0.2"]:
                pd.testing.assert_series_equal(
                    stats.loc[case], stats.loc["normal"], check_names=False
                )
