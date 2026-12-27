from pathlib import Path
import sys
import pandas as pd
import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dh.research import dragon_events as d


def test_consecutive_sessions_and_censoring(monkeypatch):
    monkeypatch.setattr(d, "src", lambda n: n)
    with duckdb.connect() as c:
        c.execute(
            "create table daily as select '2020010'||i as trade_date from range(1,8) t(i)"
        )
        c.execute(
            "create table stock_st as select '600003.SH' ts_code,'20200102' trade_date"
        )
        c.execute(
            """create table limit_list_d as select code ts_code,
          '2020010'||(i+case when code='600002.SH' and i>1 then 1 when code='600004.SH' then 4 else 0 end) as trade_date,
          i limit_times,'U' as "limit",'test' as name,'x' industry,0 open_times,93500 first_time,93500 last_time,1 fd_amount,1 float_mv
          from range(1,5) t(i) cross join (values ('600001.SH'),('600002.SH'),('600003.SH'),('600004.SH'),('300001.SZ')) v(code)"""
        )
        d.events(c)
        assert c.execute("select ts_code,dragon from starts order by 1").fetchall() == [
            ("600001.SH", 1),
            ("600002.SH", 0),
            ("600003.SH", 0),
        ]


def test_empty_portfolio():
    env = (["20250701", "20250702"], {}, {}, {}, {})
    row, _ = d.v8.simulate(env, {}, d.v8.Allocation({}, {}, {}), pd.DataFrame())
    assert row["ret"] == row["fees"] == row["n"] == 0


def test_tied_scores_do_not_expand_watchlist():
    x = pd.DataFrame(dict(dt=["a", "a", "b"], s=[0.1, 0.1, 0.2]))
    assert d.rank_day(x, "s").tolist() == [1, 2, 1]


def test_yearly_cutoff():
    x = pd.DataFrame(
        dict(
            dt=pd.bdate_range("2022-01-03", periods=280).strftime("%Y%m%d"),
            i=range(280),
            y=[1, 0] * 140,
        )
    )
    x["year"] = x.dt.str[:4].astype(int)
    x["feature"] = x.i % 5
    a, audit = d.fit_rank(x, ["feature"], "y", 2023)
    x.loc[x.i >= 255, "y"] = 1
    b, _ = d.fit_rank(x, ["feature"], "y", 2023)
    assert audit["n"] == 255 and (a == b).all()
