import json
from datetime import datetime
import numpy as np
import pandas as pd
import pytest
from dh import backend as api
from dh.live import monitor, forward
from dh.research import integrated as it, early_models
from dh.data.duck import src, connect


def test_stale_future_duplicate_and_invalid_quotes():
    now = datetime(2026, 12, 25, 9, 35, 23, tzinfo=monitor.CN)

    def quote(code, stamp):
        return dict(
            ts_code=code,
            quote_time=stamp,
            amount_yuan=1e8,
            price=10.0,
            open=9.0,
            prev_close=9.9,
            limit_up=10.89,
            ask1=10.01,
            ask1_vol=100,
        )

    rows = [
        quote(str(i), "202612250935" + s)
        for i, s in enumerate(["03", "02", "24", "23"])
    ]
    rows.extend(
        [
            rows[3],
            quote("4", "20261224093523"),
            dict(rows[0], ts_code="5", price=np.nan),
        ]
    )
    assert monitor.fresh(rows, now).ts_code.tolist() == ["0"]


@pytest.mark.parametrize(
    "value", ["20260230", "../../secret", "2026122", "20261225 ", ""]
)
def test_date_guard(value):
    with pytest.raises(ValueError):
        api.dispatch("forward", value)


def test_no_historical_fallback():
    with pytest.raises(ValueError):
        api.dispatch("session")
    with pytest.raises(ValueError):
        api.dispatch("capture", "20261225")
    with pytest.raises(ValueError):
        api.dispatch("replay", strategy="../accounts")


def test_replay_and_dates():
    dates = api.dispatch("calendar")["history"]
    rows = api.dispatch("research")
    for row in rows:
        r = api.dispatch("replay", strategy=row["strategy"], condition=row["condition"])
        assert [n["day"] for n in r["nav"]] == dates
        assert r["nav"][-1]["equity"] / 50000 - 1 == pytest.approx(row["ret"])
        assert all(o["day"] >= o["entry"] for o in r["orders"])
        assert row["open_end"] == 0
    session = api.dispatch("session", dates[-1])
    assert session["context"]["prev"] < dates[-1]
    assert not any(
        {"dt15", "buyable41", "is_true_monster_entry", "ret3_41", "lim_today"} & set(r)
        for r in session["watch"]
    )
    json.dumps(session, allow_nan=False)
    assert rows[0]["ret"] == pytest.approx(0.722417, abs=1e-5)


def test_cutoffs_and_missing_data():
    x = pd.read_parquet(it.OUT / "observe.parquet")
    for col in [k for k in x.columns if k.endswith("_date")]:
        assert x[col].dropna().lt(x.loc[x[col].notna(), "dt"]).all()
    y = it.grade(x.head(5).assign(in_alert=np.nan, auc_ticks=0))
    assert not y.clean.any() and not y.auction_ok.any()
    assert y.auction_score.eq(0.5).all()


def test_incomplete_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(it, "OUT", tmp_path)
    (tmp_path / "publishing").touch()
    with pytest.raises(RuntimeError):
        api.dispatch("research")


def test_rebuild_from_observed_bars_and_mark(tmp_path, monkeypatch):
    with connect(4) as c:
        dt = "20261225"
        prev = monitor.previous(c, dt)
        u = monitor.prior(c, prev)
        c.read_parquet(str(early_models.RAW)).create_view("bars")
        q = c.execute(
            f"""with prices as (select ts_code,sum(amount) cash5,arg_max(close,minute_no) px
        from bars where dt=? and minute_no between 31 and 35 group by 1)
        select prices.*,d.open,d.pre_close,l.up_limit from prices join {src('daily')} d using(ts_code)
        join {src('stk_limit')} l using(ts_code,trade_date) where trade_date=?""",
            [dt, dt],
        ).df()
        q = q.assign(ask1=np.nan, ask1_vol=np.nan)
        y = monitor.scan(c, dt, q, u, prev)
        assert len(y) > 0 and not y.quote_ok.any() and not y.qty.any()
        assert y.training_end.lt(dt).all() and not y.complete.any()
    monkeypatch.setattr(forward, "DERIVED_DIR", tmp_path)
    assert forward.assess(dt)["state"] == "not_recorded"
    folder = tmp_path / "forward" / dt
    folder.mkdir(parents=True)
    y.to_parquet(folder / "093500_watch.parquet")
    result = forward.assess(dt)
    assert result["rows"][0]["rank"] == 1
    assert len(result["rows"]) == len(y)


def test_rpc_isolation_and_quote_age(monkeypatch):
    def fake(codes):
        return dict(
            rows=[dict(ts_code=codes[0], quote_time="20010101093500")], failed=0
        )

    monkeypatch.setattr(monitor.quotes, "fetch_quotes", fake)
    for request in [
        "bad",
        {},
        dict(cmd="quotes", codes=["../../bad"]),
        dict(cmd="forward", dt="20260231"),
    ]:
        result = json.loads(api.respond(request))
        assert not result["ok"] and result["data"] is None
    r = json.loads(api.respond(dict(cmd="quotes", codes=["600000.SH", "000001.SZ"])))
    assert r["ok"] and r["data"]["missing"] == ["000001.SZ"]
    assert r["data"]["rows"][0]["fresh"] is False


def test_prior_market_breadth():
    df = pd.read_parquet(it.OUT / "market.parquet")
    assert df.prev.lt(df.dt).all()
    assert df.loc[df.breadth_sources.lt(3), "breadth_median"].isna().all()
    assert df.breadth_median.dropna().between(0, 1).all()
    plan = pd.read_csv(it.OUT / "breadth20_plan.csv", dtype={"dt": str})
    assert plan.dt.isin(df.loc[df.breadth_median.ge(0.2), "dt"]).all()
