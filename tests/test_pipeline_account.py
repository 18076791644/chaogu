import sys
from pathlib import Path
from dataclasses import replace
from datetime import datetime
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dh.data import duck
from dh.live import daily_sync as sync, universe
from dh.sim.account import Bar, price, shares, outcome, simulate
from dh.research.walk_account import train_mask, FEATURES

b = Bar(10.0, 1.0, 11.0, 9.0, 10.0, 9.5, 10.5, 5)


def test_limits_and_missing():
    assert price(replace(b, vwap=11.0, low=11.0, high=11.0), True)[1] == "locked_up"
    assert price(replace(b, vwap=11.0, low=10.99, high=11.0), True)[0] == 11
    assert price(replace(b, bars=4), False)[0] is None
    assert price(replace(b, vwap=15.0), True)[1] == "bad_vwap"
    assert shares(1000.0, 10.0) == 0


def test_roll_cash_and_known_time():
    days = ["a", "b", "c", "d", "e"]
    m = {
        ("A", "b"): b,
        ("A", "c"): replace(b, low=9.0, high=9.0, close=9.0, vwap=9.0),
        ("A", "e"): replace(
            b, adj=2.0, close=5.0, vwap=5.0, low=4.8, high=5.1, up=5.5, down=4.5
        ),
    }
    picks = {"b": ["A"], "e": ["B"]}
    nav, tr = simulate(days, m, picks, 10000, 1)
    assert [x["status"] for x in tr] == [
        "buy",
        "locked_down",
        "no_daily",
        "sell",
        "no_slot",
    ]
    assert tr[3]["held"] == 3 and nav[3]["stale"] == 1
    assert nav[-1]["cash"] == pytest.approx(10000 + tr[3]["pnl"])
    ret, known = outcome("A", 0, days, m)
    assert known == "e" and ret == pytest.approx(
        tr[3]["pnl"] / (10000 - nav[1]["cash"])
    )
    assert simulate(days[:-1], m, picks, 10000, 1)[0][-1]["positions"] == 1
    assert simulate(days, m, picks, 10000, 1, costs=False)[0][-1]["equity"] == 10000


def test_purge():
    df = pd.DataFrame(
        dict(
            trade_date=["20250128"] * 3,
            known=["20250131", "20250201", None],
            label=[1, 2, 3],
        )
    )
    assert train_mask(df, "20250201").tolist() == [True, False, False]
    assert not any(x.startswith("next_") for x in FEATURES)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    inc = tmp_path / "inc"
    for obj, k, v in [
        (duck, "INC_DIR", inc),
        (duck, "CLEAN_DIR", tmp_path),
        (sync, "INC_DIR", inc),
        (sync, "PARQ_DIR", inc / "parquet"),
        (sync, "LOG_DIR", inc / "logs"),
        (sync, "HEARTBEAT", inc / "heartbeat.json"),
    ]:
        monkeypatch.setattr(obj, k, v)
    pd.DataFrame(
        {"trade_date": ["20260105"], "ts_code": ["A"], "close": [10.0]}
    ).to_parquet(tmp_path / "daily.parquet")
    pd.DataFrame({"ts_code": ["A", "B"], "market": ["主板", "主板"]}).to_parquet(
        tmp_path / "stock_basic.parquet"
    )
    return tmp_path


def test_merge_and_empty(isolated):
    for date in ("20260105", "20260106"):
        p = sync.publish(
            pd.DataFrame(dict(trade_date=[date], ts_code=["B"], close=[11.0])),
            "daily",
            date,
        )
    with pytest.raises(ValueError):
        sync.publish(pd.DataFrame(), "daily", date)
    assert p.exists()
    with duck.connect() as con:
        assert con.execute(
            f"select ts_code from {duck.src('daily')} order by trade_date"
        ).fetchall() == [("A",), ("B",)]
        assert (
            con.execute(f"select count(*) from {duck.history('daily')}").fetchone()[0]
            == 1
        )
    assert universe.load_mainboard_universe() == ["B"]


def test_sync_fails(isolated, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls):
            return cls(2026, 1, 6, 16)

    monkeypatch.setattr(sync, "datetime", Clock)
    pd.DataFrame(dict(cal_date=["20260106"], is_open=[1], exchange=["SSE"])).to_parquet(
        isolated / "trade_cal.parquet"
    )

    def fail(date):
        raise RuntimeError("offline")

    monkeypatch.setitem(sync.fd.FETCHERS, "daily", fail)
    assert sync.main(["--tables", "daily"]) == 1
    assert not sync.PARQ_DIR.exists()
    pd.DataFrame(dict(cal_date=["20260105"], is_open=[1], exchange=["SSE"])).to_parquet(
        isolated / "trade_cal.parquet"
    )
    with pytest.raises(RuntimeError, match="交易日历"):
        sync.latest_trade_date()
