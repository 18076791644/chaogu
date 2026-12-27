"""Guard timing, model separation, reporting and the PC protocol."""

import json
import numpy as np
import pandas as pd
import pytest
from dh import backend
from dh.pulse import signals, auction, forward, service, backtest, panel
from dh.data.duck import connect


def test_exchange_cutoffs_and_proxy():
    ticks = pd.DataFrame(
        [
            dict(
                date=20261126,
                ts_code="000158.SZ",
                time=t,
                bid_vol1=500,
                ask_vol1=500,
                bid_vol2=100,
                ask_vol2=0,
                bid_px1=100000,
                price=price,
            )
            for t, price in [
                (91959000, 0),
                (92000000, 0),
                (92359000, 0),
                (92459000, 0),
                (92501000, 105000),
                (92507000, 500000),
            ]
        ]
    )
    with connect(2) as c:
        row = auction.extract(c, ticks).iloc[0]
    assert row.rush == pytest.approx(0.05) and row.final_time == 92501000
    df = pd.DataFrame(
        [
            dict(
                quote_time=t,
                ts_code="x",
                source="tencent",
                open=10.0,
                bid1=10.0,
                bid1_vol=2,
                ask1_vol=1,
                bid2_vol=1,
                ask2_vol=1,
                fetched_at="2026-11-26T09:25:02.000",
            )
            for t in ("20261126092503", "20261126092501", "20261125092502")
        ]
    )
    snap = forward.proxy(df, "20261126")
    assert len(snap) == 1 and snap.bid_vol1.iloc[0] == 200


def test_no_labels_in_features():
    assert not set(signals.BASE + signals.AUCTION) & set(
        signals.TARGETS
        + ["board", "next_board", "third_board", "maturity", "exit_px", "next_px"]
    )
    dest = service.current()
    x = pd.read_parquet(dest / "rank35.parquet")
    assert x.trained_through.lt(x.dt).all()
    assert x.prev.lt(x.dt).all()
    assert x.dt.nunique() == 364
    assert x.loc[~x.quality, signals.AUCTION].isna().all().all()
    for style in ("early", "execution", "balanced", "reversal", "pursuit"):
        pd.testing.assert_frame_equal(
            signals.shortlist(x, style=style)[signals.KEY],
            signals.shortlist(
                x.assign(net=99, seal=1, multi=1, board=0, fill_lot=0), style=style
            )[signals.KEY],
        )


def test_public_contract_and_failures():
    day = backend.dispatch("pulse_day", "20261126")
    assert list(day) == ["0935", "0940"]
    for obj in day.values():
        assert obj["mode"] == "watch_only"
        assert all(
            not set(row) & {"net", "multi", "maturity", "board", "fill_lot", "next_px"}
            for row in obj["rows"]
        )
        assert all(row["evidence"] for row in obj["rows"])
    assert all(
        row["maturity"] < "20261126"
        for row in backend.dispatch("pulse_cases", "20261126", "ice")
    )
    with pytest.raises(ValueError):
        backend.dispatch("pulse_replay", strategy="../secret")
    with pytest.raises(ValueError):
        backend.dispatch("pulse_forward", "20260230")
    assert not json.loads(backend.respond(dict(cmd="pulse_capture", dt="20261126")))[
        "ok"
    ]


def test_account_capture_and_reconciliation():
    data = backend.dispatch("pulse_report")
    assert {r["strategy"] for r in data["results"]} >= set(signals.TRACKS)
    for row in data["results"]:
        if row["condition"] not in ("normal", "stress"):
            continue
        data = backend.dispatch(
            "pulse_replay", strategy=row["strategy"], condition=row["condition"]
        )
        assert len(data["nav"]) == 364
        assert min(n["cash"] for n in data["nav"]) >= -0.01
        assert row["ret"] == pytest.approx(data["nav"][-1]["equity"] / 50000 - 1)
        assert row["captured"] <= row["n"] + row["open_end"]
        if row["strategy"] == "baseline" and row["condition"] == "normal":
            assert row["ret"] == pytest.approx(0.904147, abs=1e-5)
            assert row["captured"] == 2 and row["universe"] == 929


def test_exit_day_excluded():
    orders = pd.DataFrame(
        [
            dict(side="buy", qty=100, code="a", entry="01", day="01", status="buy"),
            dict(side="sell", qty=100, code="a", entry="01", day="03", status="sell"),
        ]
    )
    assert backtest.capture(orders, {"a": ["01", "03"]}) == {("a", "01")}


def test_forward_calendar_guard():
    with pytest.raises(ValueError):
        forward.score(
            service.current(),
            pd.DataFrame(
                {"dt": ["20261126"], "prev": ["20261125"], "ts_code": ["000158.SZ"]}
            ),
            None,
            None,
            35,
        )
    with pytest.raises(ValueError):
        panel.date_key("20260230")


def test_forward_shape_without_auction(tmp_path, monkeypatch):
    # Dry fixture for plumbing only. No network, no writes to real forward logs.
    monkeypatch.setattr(forward, "ROOT", tmp_path)
    prior = forward.prepare("20261228")
    with connect(4) as c:
        q = c.execute(
            f"""select ts_code,open,close px,pre_close,amount*100 cash5,pre_close*1.1 up_limit,close ask1,3 ask1_vol
        from {panel.src('daily')} where trade_date='20261225'"""
        ).df()
    data, mood = forward.score(service.current(), prior, q, pd.DataFrame(), 35)
    assert len(data) > 0 and not data.qty.any() and not data.quality.any()
    assert not signals.impulse(data).shape[0]
    assert service.view(data, mood)["mode"] == "watch_only"
    with pytest.raises(ValueError):
        forward.score(service.current(), prior, q.head(10), pd.DataFrame(), 35)
