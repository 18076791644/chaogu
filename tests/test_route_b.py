"""No-network tests. Integration uses the fresh, separately archived Route B run."""

import ast, os, re
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from dh.route_b.chips import CHIPS, calculate
from dh.route_b.events import archive, local_boards, asof, index_data, MASK
from dh.route_b.live import infer
from dh.free_hold.verify import synthetic


def test_isolation():
    root = Path(__file__).resolve().parents[1] / "src/dh/route_b"
    deny = r"data/+derived|derived_dir|entry_eval|observe\.parquet|training\.parquet|pred\.parquet|market\.parquet|breadth20_plan|limit_events|pool\.parquet|cyq_perf|cyq_chips|moneyflow|kpl_|limit_cpt_list|ths_hot|dc_hot|hm_detail|margin|fina_|income|balancesheet|cashflow|forecast|stk_holder|anns_d|stk_alert|stk_high_shock|share_float|block_trade|auction|adj_factor|context\.py"
    for path in root.rglob("*.py"):
        src = path.read_text(encoding="utf-8-sig").replace(chr(92), "/")
        assert not re.search(deny, src, re.I), path
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("dh."):
                assert (
                    n.module.startswith("dh.free_hold.")
                    or n.module == "dh.live.free_daily"
                )
            if isinstance(n, ast.Import):
                assert not any(i.name.startswith("dh.") for i in n.names)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                assert n.func.id not in ("eval", "exec", "__import__", "compile")
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                assert not re.search(deny, n.value, re.I)


def test_prefix():
    x = pd.DataFrame(
        dict(
            ts_code="x",
            dt=["20220103", "20240103", "20240104"],
            low=9,
            high=11,
            close=[10, 10, 11],
            pre_close=10,
            amount=1000,
            units=100,
            turnover_ratio=[5, 5, 110],
        )
    )
    y = calculate(x)
    pd.testing.assert_frame_equal(y.iloc[:2], calculate(x.iloc[:2]))
    assert y.iloc[0][CHIPS].isna().all()
    assert abs(y.iloc[1].free_winner_rate - 0.5) < 0.001


@pytest.fixture(scope="module")
def root():
    path = Path(os.environ.get("ROUTE_B", "../audit_free/route_b"))
    if not path.exists():
        pytest.skip("run Route B first")
    return path


def test_grid(root):
    x = pd.read_csv(root / "results.csv")
    assert len(x) == 56 and not x.duplicated(["source", "step", "timing", "case"]).any()
    assert not x.stale.sum() and not x.open_end.sum()
    np.testing.assert_allclose(
        x[["pnl1", "pnl2", "pnl3"]].sum(axis=1), 50000 * x.ret, atol=0.0001
    )
    for f in ["first/folds.csv", "ridge.csv"]:
        z = pd.read_csv(root / f)
        assert (z["last"] < z.cut).all()
    assert len(z) == 6


@pytest.mark.parametrize(
    "day,clock",
    [("20250701", 35), ("20250701", 60), ("20250702", 60), ("20260902", 60)],
)
def test_one_day(root, day, clock):
    base = root / "base"
    previous, ticks, idx, sectors, _ = synthetic(base, day, False)
    prev = idx["quote_time"][:8]
    ticks = ticks[ticks.minute_no <= clock]
    hist = pd.read_parquet(base / "history.parquet", filters=[("dt", "<=", prev)])
    chips = pd.read_parquet(root / "chips.parquet", filters=[("dt", "=", prev)])
    boards = []
    for name, past in zip(("list", "inst"), local_boards(root)):
        fresh = pd.read_parquet(root / "em" / f"{name}{prev}.parquet")
        assert fresh.trade_date.eq(prev).all()
        boards.append(
            pd.concat(
                [past[past.trade_date < prev], fresh[past.columns]], ignore_index=True
            )
        )
    indices = index_data(root)
    end = pd.Timestamp(prev)
    part = (
        (end - pd.Timedelta(days=20)).date().isoformat() + "_" + end.date().isoformat()
    )
    sales = pd.read_parquet(root / "em/reduce" / part / "rows.parquet")
    deals = pd.read_parquet(root / "em/block" / part / "rows.parquet")
    rebuilt = asof(
        pd.read_parquet(base / "cal.parquet").query("dt<=@prev").tail(60),
        hist,
        indices[indices.dt <= prev],
        *boards,
        deals,
        sales,
    )
    expected = pd.read_parquet(root / "events.parquet", filters=[("prev", "=", prev)])
    for field in MASK:
        assert set(
            rebuilt.loc[(rebuilt.prev == prev) & rebuilt[field], "ts_code"]
        ) == set(expected.loc[expected[field], "ts_code"])
    a, m, b, e, *picks = infer(
        root,
        day,
        previous,
        ticks,
        idx,
        sectors,
        chips,
        hist,
        indices[indices.dt <= prev],
        *boards,
        deals[deals.TRADE_DATE.str[:10].str.replace("-", "") <= prev],
        sales[sales.NOTICE_DATE.str[:10].str.replace("-", "") <= prev],
        clock,
    )

    def check(x, y, cols):
        if isinstance(y, str):
            y = pd.read_parquet(root / y, filters=[("dt", "=", day)])
        left = x.set_index("ts_code").sort_index()
        right = y.set_index("ts_code").sort_index()
        assert left.index.tolist() == right.index.tolist()
        np.testing.assert_allclose(
            left[cols].to_numpy(float),
            right[cols].to_numpy(float),
            rtol=1e-10,
            atol=1e-12,
            err_msg=str(cols),
        )

    check(a, "first/signals.parquet", ["p_prior", "p_break", "p_premium", "p_seal"])
    check(m, "ranked.parquet", ["leader", "flow", "confirm", "learned", "total"])
    check(e, "base/qq/exit.parquet", ["p_exit"])
    if clock == 60:
        check(b, "base/breakout/ten.parquet", ["p_fill", "p_profit", "p_loss"])
    for name, plan in zip(("qq", "qq_scope"), picks):
        ref = pd.read_csv(root / f"{name}_4_after/decisions.csv", dtype={"dt": str})
        check(plan, ref[(ref.dt == day) & (ref.decision <= clock)], ["decision"])
    assert len(picks[1]) > 0


def test_publication_embargo(root):
    cal = pd.read_parquet(root / "base/cal.parquet").tail(60)
    prev = cal.dt.iloc[-1]
    h = pd.read_parquet(
        root / "base/history.parquet", filters=[("dt", ">=", cal.dt.iloc[0])]
    )
    deals = archive(root, "block").iloc[:1].copy()
    sales = archive(root, "reduce").iloc[:1].copy()
    code = h.ts_code.iloc[0]
    deals["SECURITY_CODE"] = sales["SECURITY_CODE"] = code[:6]
    deals["TRADE_DATE"] = "2026-12-26"
    deals["PREMIUM_RATIO"] = -0.10
    deals["DEAL_PRICE"] = 0.9 * deals.CLOSE_PRICE
    sales["NOTICE_DATE"] = "2026-12-24"
    sales["DIRECTION"] = "减持"
    sales["EITIME"] = "2026-12-26"
    board, seats = local_boards(root)

    def frame():
        z = asof(cal, h, index_data(root), board, seats, deals, sales)
        return z[(z.ts_code == code) & (z.prev == prev)]

    assert not frame()[["discount", "reduced"]].any().any()
    sales["EITIME"] = deals["TRADE_DATE"] = "2026-12-25"
    assert frame()[["discount", "reduced"]].iloc[0].all()
