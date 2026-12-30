import ast, json, re
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
from dh.free_hold.verify import synthetic
from dh.free_v3.model import STATE, CHIPS, read, KNOWN, DEV
from dh.free_v3.live import infer
from dh.free_v3.replay import choose, digest, grid

ROOT = Path("../audit_free/free_v3")
DEST = ROOT / "validation"
DOC = Path("docs")


def test_isolation():
    deny = r"data/+derived|derived_dir|entry_eval|observe\.parquet|training\.parquet|pred\.parquet|market\.parquet|breadth20_plan|limit_events|pool\.parquet|cyq_|moneyflow|kpl_|limit_cpt_list|ths_hot|dc_hot|hm_detail|margin|fina_|income|balancesheet|cashflow|forecast|stk_holder|anns_d|stk_alert|stk_high_shock|share_float|block_trade|auction|adj_factor|context\.py|pool_rows|limit_list_d|lift_stage|executive_hold|autopsy"
    files = list(Path("src/dh/free_v3").rglob("*.py"))
    assert len(files) >= 5
    for p in files:
        src = p.read_text(encoding="utf-8-sig")
        assert not re.search(deny, src.replace(chr(92), "/"), re.I), p
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                assert not re.search(deny, n.value, re.I)
            if (
                isinstance(n, ast.ImportFrom)
                and not n.level
                and n.module.startswith("dh.")
            ):
                assert n.module.startswith(("dh.free_hold.", "dh.free_v2."))
            if isinstance(n, ast.Import):
                assert not any(i.name.startswith("dh.") for i in n.names)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                assert n.func.id not in ("eval", "exec", "compile", "__import__")


def test_lock():
    record = json.loads((DOC / "free-v3-lock.json").read_text())
    assert record["cut"] == DEV
    assert digest(DOC / "free-v3-development.csv") == record["selection"]
    df = pd.read_csv(DOC / "free-v3-development.csv")
    assert len(df) == len(list(grid())) == 156
    s = df.assign(ret=df.stress, dd=df.stress_dd, case="stress")
    _, ids = choose(pd.concat([df, s]))
    assert ids == record["ids"]
    for k, i in ids.items():
        assert list(list(grid())[int(i[1:])]) == record["configs"][k]


local = pytest.mark.skipif(
    not (DEST / "audit.csv").exists(), reason="requires V3 archive"
)


@local
def test_validation():
    df = pd.read_csv(DEST / "audit.csv")
    assert len(df) == 12 and not df.stale.any() and not df.open_end.any()
    np.testing.assert_allclose(
        df[["pnl1", "pnl2", "pnl3"]].sum(axis=1), 50000 * df.ret, atol=1e-6
    )
    folds = pd.read_csv(DEST / "folds.csv")
    assert (folds["last"] < folds.cut).all()
    assert (ROOT / "lock.json").read_bytes() == (DOC / "free-v3-lock.json").read_bytes()
    table = pd.read_csv(DOC / "free-v3-development.csv").set_index("name")
    for name, key in dict(Free_Max="D116", Free_Balanced="D000", Only23="D150").items():
        for case, col in [("normal", "ret"), ("stress", "stress")]:
            v = pd.read_csv(DEST / name / (case + "_nav.csv"))
            assert len(v) == 364
            assert v.loc[
                v.day == int(DEV), "equity"
            ].item() / 50000 - 1 == pytest.approx(table.loc[key, col])


@local
@pytest.mark.parametrize(
    "day,clock",
    [("20250701", 35), ("20250702", 60), ("20260902", 35), ("20260902", 60)],
)
def test_day(tmp_path, day, clock):
    previous, ticks, idx, sectors, _ = synthetic(STATE, day, False)
    prev = idx["quote_time"][:8]
    (tmp_path / "verified").mkdir()
    pd.DataFrame(list(sectors.items()), columns=["ts_code", "sector"]).to_parquet(
        tmp_path / "verified" / (prev + ".parquet")
    )
    end = pd.Timestamp(prev)
    part = (
        (end - pd.Timedelta(days=20)).date().isoformat() + "_" + end.date().isoformat()
    )

    def em(k):
        return pd.read_parquet(CHIPS.parent / "em" / k / part / "rows.parquet")

    heads, m, b, e, orders, meta = infer(
        STATE,
        ROOT,
        day,
        previous,
        ticks[ticks.minute_no <= clock],
        idx,
        tmp_path,
        read("indices", prev),
        em("block"),
        em("reduce"),
        pd.read_parquet(CHIPS, filters=[("dt", "=", prev)]),
        clock,
    )
    assert meta["map_date"] == prev

    def check(x, y, cols):
        pd.testing.assert_frame_equal(
            x.set_index("ts_code")[cols].sort_index(),
            y.set_index("ts_code")[cols].sort_index(),
            check_dtype=False,
            rtol=1e-10,
            atol=1e-12,
        )

    for mode, path, root in [
        ("original", "qq/first", STATE),
        ("chips", "chips/scores", DEST),
    ]:
        check(heads[mode], read(path, day, day, root=root), ["p_" + k for k in KNOWN])
    check(m, read("ranked", day, day), ["total", "learned"])
    check(e, read("qq/exit", day, day), ["p_exit"])
    if clock == 60:
        check(b, read("feb/ten", day, day), ["p_fill", "p_profit", "p_loss"])
    for name, p in orders.items():
        ref = read(name + "/plan", day, day, root=DEST)
        check(p, ref[ref.decision <= clock], ["decision"])
