import ast, re
from pathlib import Path
import pandas as pd, numpy as np, pytest
from dh.free_v2 import sector
from dh.free_v2.live import infer
from dh.free_v2.portfolio import archive, MASK
from dh.free_v2.risk import asof
from dh.free_hold.verify import synthetic


def test_isolation():
    root = Path(__file__).resolve().parents[1] / "src/dh/free_v2"
    deny = r"data/+derived|derived_dir|entry_eval|observe\.parquet|training\.parquet|pred\.parquet|market\.parquet|breadth20_plan|limit_events|pool\.parquet|cyq_perf|cyq_chips|moneyflow|kpl_|limit_cpt_list|ths_hot|dc_hot|hm_detail|margin|fina_|income|balancesheet|cashflow|forecast|stk_holder|anns_d|stk_alert|stk_high_shock|share_float|block_trade|auction|adj_factor|context\.py"
    for path in root.rglob("*.py"):
        src = path.read_text(encoding="utf-8-sig").replace(chr(92), "/")
        assert not re.search(deny, src, re.I), path
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("dh."):
                assert (
                    n.module.startswith("dh.free_hold.") or n.module == "dh.free_hold"
                )
            if isinstance(n, ast.Import):
                assert not any(i.name.startswith("dh.") for i in n.names)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                assert n.func.id not in ("eval", "exec", "__import__", "compile")
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                assert not re.search(deny, n.value, re.I)


@pytest.fixture(scope="module")
def root():
    p = Path("../audit_free/bridge/state")
    if not (p / "audit.csv").exists():
        pytest.skip("requires independent V2 build")
    return p


def test_sector(tmp_path):
    x = pd.DataFrame(
        dict(
            ts_code=["A", "A", "B"],
            in_date=["20250101", "20250201", "20250301"],
            out_date=["20250201", None, None],
            l2_code=["a", "b", "b"],
            l2_name=["old", "new", "new"],
        )
    )
    assert sector.historical(x, "20250131").sector.tolist() == ["old"]
    assert sector.historical(x, "20250201").sector.tolist() == ["new"]
    sector.append(tmp_path, x)
    with pytest.raises(FileExistsError):
        sector.append(tmp_path, x)
    with pytest.raises(LookupError):
        sector.snapshot(tmp_path, "20010101")
    assert sector.snapshot(tmp_path, sector.today())[1].equals(x)


def test_ledger(root):
    df = pd.read_csv(root / "audit.csv")
    assert len(df) == 32 and not df.stale.any() and not df.open_end.any()
    np.testing.assert_allclose(
        df[["pnl1", "pnl2", "pnl3"]].sum(axis=1), 50000 * df.ret, atol=0.00001
    )
    for f in ["qq/folds.csv", "breakout/folds.csv", "feb/folds.csv", "ridge.csv"]:
        z = pd.read_csv(root / f)
        assert (z["last"] < z.cut).all()


@pytest.mark.parametrize(
    "day,clock,split,feb,confirm",
    [
        ("20250701", 35, 0, 0, 0),
        ("20250701", 60, 0, 0, 1),
        ("20250702", 60, 0, 0, 0),
        ("20260902", 60, 0, 0, 0),
        ("20260902", 60, 1, 1, 1),
        ("20250702", 35, 1, 1, 1),
    ],
)
def test_inference(root, tmp_path, day, clock, split, feb, confirm):
    previous, ticks, idx, sectors, _ = synthetic(root, day, False)
    prev = idx["quote_time"][:8]
    raw = Path("../audit_free/route_b")
    (tmp_path / "verified").mkdir()
    pd.DataFrame(list(sectors.items()), columns=["ts_code", "sector"]).to_parquet(
        tmp_path / "verified" / f"{prev}.parquet"
    )
    chips = (
        pd.read_parquet(raw / "chips.parquet", filters=[("dt", "=", prev)])
        if confirm
        else None
    )
    indices = pd.read_parquet(root / "indices.parquet")
    end = pd.Timestamp(prev)
    part = (
        (end - pd.Timedelta(days=20)).date().isoformat() + "_" + end.date().isoformat()
    )
    sales = pd.read_parquet(raw / "em/reduce" / part / "rows.parquet")
    deals = pd.read_parquet(raw / "em/block" / part / "rows.parquet")
    rebuilt = asof(
        pd.read_parquet(root / "cal.parquet").query("dt<=@prev").tail(60),
        pd.read_parquet(root / "history.parquet", filters=[("dt", "<=", prev)]),
        indices[indices.dt <= prev],
        deals,
        sales,
    )
    expected = pd.read_parquet(root / "events.parquet", filters=[("prev", "=", prev)])
    for field in MASK:
        assert set(
            rebuilt.loc[(rebuilt.prev == prev) & rebuilt[field], "ts_code"]
        ) == set(expected.loc[expected[field], "ts_code"])

    a, m, b, e, p, meta = infer(
        root,
        day,
        previous,
        ticks[ticks.minute_no <= clock],
        idx,
        tmp_path,
        indices,
        deals,
        sales,
        clock,
        chips,
        split,
        feb,
    )
    assert meta["map_date"] == prev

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

    check(a, "qq/first.parquet", ["p_prior", "p_seal", "p_break", "p_premium"])
    check(e, "qq/exit.parquet", ["p_exit"])
    check(m, "ranked.parquet", ["leader"] + (["learned", "total"] if confirm else []))
    tag = "feb" if feb else "breakout"
    if clock == 60:
        check(b, f"{tag}/ten.parquet", ["p_loss", "p_fill", "p_profit"])
    ref = pd.read_parquet(root / f"policy_{tag}_{split}_{confirm}.parquet")
    check(p, ref[(ref.dt == day) & (ref.decision <= clock)], ["decision"])
    if day != "20260902" or split:
        assert len(p) > 0


def test_publication_embargo(root):
    cal = pd.read_parquet(root / "cal.parquet").tail(60)
    prev = cal.dt.iloc[-1]
    h = pd.read_parquet(
        root / "history.parquet", filters=[("dt", ">=", cal.dt.iloc[0])]
    )
    deals = archive(Path("../audit_free/route_b"), "block").iloc[:1].copy()
    sales = archive(Path("../audit_free/route_b"), "reduce").iloc[:1].copy()
    code = h.ts_code.iloc[0]
    deals["SECURITY_CODE"] = sales["SECURITY_CODE"] = code[:6]
    deals["TRADE_DATE"] = "2026-12-26"
    deals["PREMIUM_RATIO"] = -0.10
    deals["DEAL_PRICE"] = 0.9 * deals.CLOSE_PRICE
    sales["NOTICE_DATE"] = "2026-12-24"
    sales["DIRECTION"] = "减持"
    sales["EITIME"] = "2026-12-26"

    def frame():
        z = asof(cal, h, pd.read_parquet(root / "indices.parquet"), deals, sales)
        return z[(z.ts_code == code) & (z.prev == prev)]

    assert not frame()[["discount", "reduced"]].any().any()
    sales["EITIME"] = deals["TRADE_DATE"] = "2026-12-25"
    assert frame()[["discount", "reduced"]].iloc[0].all()
