"""Execution labels are research-only. Verify shared price boundaries and T+1."""

from pathlib import Path
import pandas as pd
import pytest


def test_training_fill_matches_account(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from window_heads import executable_targets
    from window_study import execute

    x = pd.DataFrame(
        dict(
            price=10.0,
            p935=10.0,
            limit_up=11.0,
            down_limit=9.0,
            low937=10.0,
            high937=[10.05, 10.2, 10.2, 10.05],
            vol937=[20000, 20000, 20000, 19999],
            amount937=[200000, 200000, 200000, 199990],
            low938=10.0,
            high938=[10.01, 10.02, 11.0, 11.0],
            vol938=30000,
            amount938=300300,
        )
    )
    labels = pd.DataFrame(
        dict(net=0.02, seal=True, loss=False, triple=True), index=x.index
    )
    entry = executable_targets(x, x, labels, x.index, 935)
    for i, r in x.iterrows():
        got, value = execute(r, 935, 100, True, False)
        assert entry.fillna(0)[i] == pytest.approx(value / 100)
        assert labels.triple[i] == bool(got)
        if not got:
            assert labels.net[i] == 0


def test_simultaneous_sale_cannot_fund_reentry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import window_study

    dates = ["20260105", "20260106"]
    symbol = "600000.SH"
    x = pd.DataFrame(
        dict(p935=[10.0, 10.0], prev_close=10.0, close=10.0),
        index=pd.MultiIndex.from_product(
            [dates, [symbol]], names=["trade_date", "ts_code"]
        ),
    )
    picks = {(935, (0.008,)): {d: [symbol] for d in dates}}
    monkeypatch.setattr(
        window_study, "execute", lambda r, t, q, buy, stress: (q, 10 * q)
    )
    stats = window_study.simulate((dates, x, picks), (935,), (0.008,), False)
    assert stats["buys"] == 1 and stats["held"] == 0
