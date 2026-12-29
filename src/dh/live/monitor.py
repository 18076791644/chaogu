"""Observe a 09:35 main-board snapshot without reading future bars or submitting orders."""

from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np
from dh.data.duck import src, connect, DERIVED_DIR
from dh.research import (
    integrated as it,
    multisource as multi,
    active_rotation as rotation,
)
from dh.live import quotes
from dh.live.daily_signal import veto_reasons

CN = timezone(timedelta(hours=8))


def date_key(value):
    if (
        not isinstance(value, str)
        or len(value) != 8
        or not value.isascii()
        or not value.isdigit()
    ):
        raise ValueError("Expected YYYYMMDD")
    datetime.strptime(value, "%Y%m%d")
    return value


def fresh(rows, now, minute=35):
    q = pd.DataFrame(rows)
    if q.empty:
        raise ValueError("No quotes")
    now = now.astimezone(CN).replace(tzinfo=None)
    ts = pd.to_datetime(q.quote_time, format="%Y%m%d%H%M%S", errors="coerce")
    valid = (now - ts).dt.total_seconds().between(0, 20) & ts.dt.strftime(
        "%Y%m%d%H%M"
    ).eq(now.strftime("%Y%m%d") + f"09{minute:02d}")
    q = q[valid].copy()
    q = q.drop_duplicates("ts_code", keep=False)
    q = q.rename(
        columns={
            "amount_yuan": "cash5",
            "price": "px",
            "prev_close": "pre_close",
            "limit_up": "up_limit",
        }
    )
    q = q[
        [
            "ts_code",
            "cash5",
            "px",
            "open",
            "pre_close",
            "up_limit",
            "ask1",
            "ask1_vol",
            "quote_time",
        ]
    ]
    cols = ["px", "open", "cash5", "pre_close", "up_limit"]
    return q[np.isfinite(q[cols]).all(axis=1) & q[cols].gt(0).all(axis=1)]


def previous(c, dt):
    date_key(dt)
    row = c.execute(
        f"select pretrade_date from {src('trade_cal')} where exchange='SSE' and is_open=1 and cal_date=?",
        [dt],
    ).fetchall()
    if len(row) != 1 or not row[0][0] or row[0][0] >= dt:
        raise ValueError("Missing open session")
    return date_key(row[0][0])


def prior(c, prev):
    date_key(prev)
    return c.execute(
        f"""with h as (
    select ts_code,trade_date,d.close*a.adj_factor price,d.pct_chg,b.circ_mv,
    avg(price) over w5 m5,avg(price) over w10 m10,avg(price) over w20 m20,
    count(*) over w20 n,price/lag(price,5) over w-1 change5,price/lag(price,10) over w-1 change10,
    count(l.limit_times) over w10 nup
    from {src('daily')} d join {src('adj_factor')} a using(ts_code,trade_date)
    join {src('daily_basic')} b using(ts_code,trade_date)
    left join (select ts_code,trade_date,max(limit_times) limit_times from {src('limit_list_d')} where "limit"='U' group by 1,2) l using(ts_code,trade_date)
    where trade_date<='{prev}' and trade_date>=strftime(strptime('{prev}','%Y%m%d')-interval 75 day,'%Y%m%d')
    and (ts_code like '60%.SH' or ts_code like '00%.SZ')
    window w as (partition by ts_code order by trade_date),
    w5 as (partition by ts_code order by trade_date rows between 4 preceding and current row),
    w10 as (partition by ts_code order by trade_date rows between 9 preceding and current row),
    w20 as (partition by ts_code order by trade_date rows between 19 preceding and current row))
    select h.*,s.name,s.industry sector from h join {src('stock_basic')} s using(ts_code)
    where trade_date='{prev}' and n=20 and s.industry is not null and s.name not like '%ST%'
    and not exists(select 1 from {src('stock_st')} st where st.ts_code=h.ts_code and st.trade_date='{prev}')"""
    ).df()


def hazards(c, dt, prev):
    date_key(dt)
    date_key(prev)
    return c.execute(
        f"""with days as (select distinct trade_date from {src('daily')} where trade_date<='{prev}' order by 1 desc limit 20),
    recent as (select trade_date from days order by 1 desc limit 10)
    select ts_code,max(in_alert) in_alert,max(recent_high_shock) recent_high_shock,
    max(unlock_14d_ratio) unlock_14d_ratio,max(recent_reduce) recent_reduce,min(block_min_disc) block_min_disc
    from (
    select ts_code,1 in_alert,0 recent_high_shock,0 unlock_14d_ratio,0 recent_reduce,0 block_min_disc from {src('stk_alert')}
    where start_date<='{prev}' and coalesce(end_date,'99999999')>='{dt}'
    union all select ts_code,0,1,0,0,0 from {src('stk_high_shock')} where trade_date in (select * from recent)
    union all select ts_code,0,0,sum(cast(float_ratio as decimal(24,10))),0,0 from {src('share_float')}
    where ann_date<='{prev}' and float_date between '{dt}' and strftime(strptime('{dt}','%Y%m%d')+interval 14 day,'%Y%m%d') group by 1
    union all select ts_code,0,0,0,1,0 from {src('stk_holdertrade')} where in_de='DE' and ann_date between (select min(trade_date) from days) and '{prev}'
    union all select ts_code,0,0,0,0,b.price/nullif(d.close,0)-1 from {src('block_trade')} b join {src('daily')} d using(ts_code,trade_date) where trade_date in (select * from recent))
    group by 1"""
    ).df()


def scan(c, dt, q, prior_frame, prev):
    if previous(c, dt) != prev:
        raise ValueError("Previous session mismatch")
    u = prior_frame.merge(q, on="ts_code", validate="1:1")
    if len(prior_frame) < 2000 or len(u) < 0.90 * len(prior_frame):
        raise ValueError("Insufficient market coverage")
    u = u.assign(
        dt=dt,
        prev=prev,
        gain=u.px / u.pre_close - 1,
        gap=u.open / u.pre_close - 1,
        sealed=u.px.ge(u.up_limit - 0.001),
        ma10=u.m10 / u.price * u.pre_close,
        ma20=u.m20 / u.price * u.pre_close,
        trend=(u.m5 > u.m10) & (u.m10 > u.m20) & (u.price > u.m5),
    )
    x = rotation.from_snapshot(u)
    if x.empty:
        return x
    x = multi.scores(multi.panel(c, x))
    x = x[
        x.trend
        & x.bounce.ge(0.01)
        & x.change5.lt(0.08)
        & x.relative.gt(0)
        & x.heat.ge(0.8)
        & x.gain.between(-0.03, 0.04)
    ].copy()
    if x.empty:
        return x
    folds = pd.read_csv(multi.OUT / "folds.csv", dtype={"latest": str, "cutoff": str})
    folds = folds[(folds.cutoff < dt) & (folds.latest < dt) & folds.latest.notna()]
    if folds.empty:
        raise ValueError("No trained model before signal")
    model = folds.iloc[-1]
    x["training_end"] = model.latest
    x["learned"] = (x[multi.FACTORS] - 0.5) @ model[multi.FACTORS].astype(float)
    x = x.merge(it.disclosures(c, x), on=it.KEY, how="left", validate="1:1")
    x = x.merge(hazards(c, dt, prev), on="ts_code", how="left", validate="1:1")
    # Sparse event logs. A missing event is never a certification of risk coverage.
    x["warnings"] = [
        " / ".join(veto_reasons(r)) for r in x[it.RISK].fillna(0).itertuples()
    ]
    rc = pd.read_parquet(it.risk.RISK_CHIPS, filters=[("dt", "=", dt)])
    x = x.drop(columns=it.RISK).merge(rc, on=it.KEY, how="left", validate="1:1")
    auc = pd.read_parquet(it.leader_v13.AUCTION_FEAT, filters=[("dt", "=", dt)])
    x = x.merge(auc, on=it.KEY, how="left", validate="1:1")
    x = it.grade(x)
    x["composite"] = it.blended(x)
    x["quote_ok"] = x.ask1.gt(0) & x.ask1.lt(x.up_limit) & x.ask1_vol.ge(1)
    market = it.context(pd.DataFrame([dict(dt=dt, prev=prev)])).iloc[0]
    x["breadth_median"] = market.breadth_median
    x["market_ok"] = bool(
        rotation.regimes().confirm.get(prev, False) and market.breadth_median >= 0.2
    )
    x["qty"] = 0
    x["complete"] = (
        x.quote_ok
        & x.market_ok
        & x.clean
        & x.auction_ok
        & x.warnings.eq("")
        & x.support_5.notna()
        & x.dc.notna()
        & x.ths.notna()
    )
    x["risk_notes"] = [" / ".join(veto_reasons(r)) for r in x.itertuples()]
    return x.sort_values(["composite", "ts_code"], ascending=[False, True])


def capture():
    now = datetime.now(CN)
    dt = now.strftime("%Y%m%d")
    if now.strftime("%H%M") != "0935":
        raise ValueError("Capture window is 09:35 Asia/Shanghai")
    with connect(4) as c:
        prev = previous(c, dt)
        u = prior(c, prev)
        if len(u) < 2000:
            raise ValueError("Prior daily data incomplete")
        response = quotes.fetch_quotes(u.ts_code)
        now = datetime.now(CN)
        if now.strftime("%H%M") != "0935":
            raise ValueError("Missed capture window")
        q = fresh(response["rows"], now)
        folder = DERIVED_DIR / "forward" / dt
        folder.mkdir(exist_ok=True, parents=True)
        key = now.strftime("%H%M%S%f")
        q.to_parquet(folder / (key + "_quotes.parquet"), index=False)
        result = scan(c, dt, q, u, prev)
        path = folder / (key + "_watch.parquet")
        temp = path.with_suffix(".tmp")
        result.to_parquet(temp, index=False)
        temp.replace(path)
        return result
