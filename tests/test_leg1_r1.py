import json, re
from pathlib import Path
import duckdb
import pandas as pd
import numpy as np
import pytest
from dh.free_v4.path import summarize
from dh.free_v4.study import choose, digest


def test_free_boundary():
    files = list(Path("src/dh/free_v4").glob("*.py"))
    assert len(files) >= 3
    for p in files:
        assert not re.search(
            r"derived|autopsy|hybrid|limit_list|auction|cyq_|moneyflow|pool_rows|adj_factor|paid|entry_eval|research\.|\.parquet.*(risk_chips|market\.parquet)|stk_holder|stk_alert|stk_high_shock|share_float|block_trade|lift_stage|executive_hold|fina_|income|cashflow|balancesheet|forecast|anns_d|margin|ths_hot|dc_hot|kpl_|hm_detail",
            p.read_text(),
            re.I,
        )


def test_path_cutoff():
    x = pd.DataFrame(
        dict(
            ts_code="A",
            dt="20250701",
            tm=pd.date_range("09:30", "11:30", freq="min")
            .append(pd.date_range("13:01", "15:00", freq="min"))
            .strftime("%H:%M"),
            high=10,
            low=10,
            close=10,
            up_limit=10,
            amount=1,
        )
    )
    x.loc[:3, ["high", "low", "close"]] = 9
    x.loc[5, "low"] = 9
    with duckdb.connect() as c:
        c.register(
            "ticks",
            pd.concat([x, x.assign(dt="20250702"), x.iloc[1:].assign(ts_code="B")]),
        )
        y = summarize(c, "20250702")
        assert len(y) == 1 and y.prev.item() == "20250701"
        assert y.first_touch.item() == 4 and y.reopen.item() == 1


def test_records():
    lock = json.loads(Path("docs/leg1-lock.json").read_text())
    dev = Path("docs/leg1-dev.csv")
    assert lock["digest"] == digest(dev) and choose(pd.read_csv(dev)) == lock["winner"]
    for filename, n in [("paid-ablations", 16), ("hybrid", 14), ("validation", 12)]:
        df = pd.read_csv(f"docs/leg1-{filename}.csv")
        assert len(df) == n and not df.open_end.any() and not df.stale.any()
        np.testing.assert_allclose(
            df.pnl1 + df.pnl2 + df.pnl3, 50000 * df.ret, atol=1e-6
        )
    folds = pd.read_csv("docs/leg1-folds.csv")
    assert len(folds) == 72 and (folds["last"] < folds.cut).all()
    assert set(folds["mode"]) == {lock["winner"]}
    trace = pd.read_csv("docs/leg1-trace.csv")
    assert len(trace) == 28 and trace.pnl.sum() == pytest.approx(15415.57598241)


def test_archive():
    base = Path("../audit_free/leg1_r1")
    if not (base / "validation/audit.csv").exists():
        pytest.skip("local experiment")
    a = pd.read_parquet(base / "paid/full/scores.parquet").rename(
        columns={"p_prior": "prior_score"}
    )
    b = pd.read_parquet(base.parent / "autopsy/full/scored.parquet")
    cols = ["prior_score", "p_seal", "p_break", "p_premium"]
    for col in cols:
        np.testing.assert_array_equal(
            a.set_index(["dt", "ts_code"])[col].sort_index(),
            b.set_index(["dt", "ts_code"])[col].sort_index(),
        )
    dev = pd.read_csv(base / "dev/audit.csv").set_index(["name", "case"])
    for name in ["challenger", "off", "original"]:
        for case in ["normal", "stress"]:
            nav = pd.read_csv(base / "validation" / name / (case + "_nav.csv"))
            assert len(nav) == 364
            k = "round_cost" if name == "challenger" else name
            assert nav.loc[
                nav.day == 20251231, "equity"
            ].item() / 50000 - 1 == pytest.approx(dev.loc[(k, case), "ret"])
