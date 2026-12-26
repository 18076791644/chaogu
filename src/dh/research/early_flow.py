"""Early stock and sector signals, with separate after-the-fact diagnostics."""

from dh.data.duck import connect, src, DERIVED_DIR
import pandas as pd
import numpy as np
from dh.research.sell_open import calendar
from dh.research import portfolio as pf
from dh.sim.minute_fills import replay, Policy
from dh.sim.account import Bar
from dataclasses import dataclass, replace
from math import floor


OUT = DERIVED_DIR / "early_v5"
RAW = OUT / "morning.parquet"


def build():
    OUT.mkdir(exist_ok=True)
    if RAW.exists():
        return
    tmp = RAW.with_suffix(".tmp")
    with connect(5) as c:
        c.execute("set memory_limit='3500MB'")
        c.execute("set preserve_insertion_order=false")
        c.execute(
            f"""copy (select ts_code,replace(substr(trade_time,1,10),'-','') as day,
        cast(substr(trade_time,15,2) as int) as minute_no,open,high,low,close,vol,amount
        from {src('stk_mins')} where trade_time>='2025-02-01' and trade_time<'2026-12-26'
        and freq='1min' and substr(trade_time,12,5) between '09:31' and '09:41'
        and (ts_code like '60%.SH' or ts_code like '00%.SZ')) to '{tmp.as_posix()}' (format parquet, compression zstd)"""
        )
    tmp.replace(RAW)


DATA = OUT / "pool.parquet"


def pool():
    build()
    if DATA.exists():
        return
    with connect(4) as c:
        c.execute(
            "set memory_limit='6GB';set max_temp_directory_size='5GB';set preserve_insertion_order=false;pragma disable_progress_bar"
        )
        days = calendar()
        cal = pd.DataFrame(dict(dt=days[1:], prev=days[:-1]))
        c.register("cal", cal)
        c.read_parquet(str(RAW)).create_view("m")
        c.execute(
            """create temp table morning as with a as (
          select ts_code,day as dt,min_by(open,minute_no) as op,max_by(close,minute_no) as px,
           sum(amount) as cash5,sum(vol) as vol5,max(high) hi,min(low) lo
           from m where minute_no<=35 group by 1,2 having count(*)=5 and count(distinct minute_no)=5 and sum(vol)>0)
          select *,vol5/avg(vol5) over w as vr,cash5/avg(cash5) over w as surge
          from a window w as (partition by ts_code order by dt rows between 5 preceding and 1 preceding)"""
        )
        c.execute(
            f"""create temp table hist as select d.ts_code,d.trade_date,d.pre_close,d.close,d.high,
            d.pct_chg,d.amount,l.up_limit,l.down_limit,a.adj_factor,
            avg(d.close*a.adj_factor) over w+2*stddev_pop(d.close*a.adj_factor) over w as boll,
            count(*) over(partition by d.ts_code order by d.trade_date) as age,
            lag(d.close=l.up_limit) over(partition by d.ts_code order by d.trade_date) as prior_seal
            from {src("daily")} d join {src("stk_limit")} l using(ts_code,trade_date)
            join {src("adj_factor")} a using(ts_code,trade_date)
            where (d.ts_code like '60%.SH' or d.ts_code like '00%.SZ')
            and d.trade_date between '20240101' and '20261225'
            window w as (partition by d.ts_code order by d.trade_date rows between 19 preceding and current row)"""
        )
        c.execute("set disabled_optimizers='join_order,build_side_probe_side'")
        tmp = DATA.with_suffix(".tmp")
        c.execute(
            f"""copy (with mf as (select trade_date,ts_code,
           buy_lg_amount+buy_elg_amount-sell_lg_amount-sell_elg_amount as net,
           buy_lg_amount+buy_elg_amount+sell_lg_amount+sell_elg_amount as gross from {src('moneyflow')} where trade_date>='20250201')
          select m.*,cal.prev,j.l2_name as sector,b.circ_mv,
          h.close=h.up_limit as sealed,h.prior_seal,h.pct_chg as yesterday,h.close*h.adj_factor>h.boll as breakout_prev,
          m.px*d.adj_factor>h.boll as breakout,d.pre_close,m.px/d.pre_close-1 as gain,
          m.op/d.pre_close-1 as gap,m.px*m.vol5/m.cash5-1 as strength,
          f.net as lag_net,f.gross as lag_gross,
          g.net as final_net,g.gross as final_gross,d.close/m.px-1 as later,d.close=d.up_limit as hit
          from morning m join cal using(dt)
          join hist h on h.ts_code=m.ts_code and h.trade_date=cal.prev
          join hist d on d.ts_code=m.ts_code and d.trade_date=m.dt
          join {src('daily_basic')} b on b.ts_code=m.ts_code and b.trade_date=cal.prev
          join {src('index_member_all')} j on j.ts_code=m.ts_code and j.in_date<=cal.prev and (j.out_date is null or j.out_date>cal.prev)
          left join mf f on f.ts_code=m.ts_code and f.trade_date=cal.prev
          left join mf g on g.ts_code=m.ts_code and g.trade_date=m.dt
          anti join {src('stock_st')} st on st.ts_code=m.ts_code and st.trade_date=m.dt
          where h.age>=120 and m.cash5>0 and d.pre_close>0 and d.up_limit/d.pre_close between 1.09 and 1.11
          qualify row_number() over(partition by m.ts_code,m.dt order by j.in_date desc,j.l2_code)=1
          order by m.dt,m.ts_code) to '{tmp.as_posix()}' (format parquet,compression zstd)"""
        )
        tmp.replace(DATA)
        print(
            c.execute(
                f"select count(*),count(distinct dt),count(distinct sector),count(lag_net) from '{DATA.as_posix()}'"
            ).fetchall()
        )


def sectors(x, days):
    # Build the pre-open list only from completed observations on previous sessions.
    x = x.assign(
        up=x.gain > 0,
        move=x.gain > 0.02,
        active=x.cash5.groupby(x.dt).rank(pct=True) > 0.95,
    )
    a = (
        x.groupby(["dt", "sector"])
        .agg(
            n=("gain", "size"),
            volume=("cash5", "sum"),
            pop=("surge", "median"),
            breadth=("up", "mean"),
            winners=("move", "mean"),
            advance=("gain", "mean"),
            heavy=("active", "sum"),
            net=("final_net", "sum"),
            gross=("final_gross", "sum"),
            rest=("later", "mean"),
            seals=("hit", "mean"),
            coverage=("final_net", "count"),
        )
        .reset_index()
    )
    a = a[a.n >= 8].copy()
    a["flow"] = (a.net / a.gross).where(a.coverage >= 0.8 * a.n)
    a["day_ret"] = (1 + a.advance) * (1 + a.rest) - 1
    a["flow3"] = a.groupby("sector").flow.transform(
        lambda s: s.rolling(3, min_periods=2).mean()
    )
    a["trend"] = a.groupby("sector").day_ret.transform(
        lambda s: s.rolling(5, min_periods=3).mean()
    )

    def rank(cols):
        return a.groupby("dt")[cols].rank(pct=True).mean(axis=1)

    a["pre"] = rank(["flow", "flow3", "trend", "seals"])
    prev = a[["dt", "sector", "pre"]].copy()
    prev["pre_rank"] = prev.pre.groupby(prev.dt).rank(pct=True)
    prev.dt = prev.dt.map(dict(zip(days, days[1:])))
    a["pulse"] = rank(["volume", "pop", "breadth", "winners", "advance", "heavy"])
    a = a.drop(columns="pre").merge(
        prev, on=["dt", "sector"], how="left", validate="1:1"
    )
    a["heat"] = 0.7 * a.pulse + 0.3 * a.pre.fillna(0.5)
    a["hot"] = a.heat.groupby(a.dt).rank(pct=True)
    a["future_rank"] = a.rest.groupby(a.dt).rank(pct=True)
    a["flow_rank"] = a.flow.groupby(a.dt).rank(pct=True)
    return a


def candidates(x, a):
    y = x[
        (x.dt >= "20250206")
        & x.gain.between(0.009999999, 0.050000001)
        & (x.cash5 >= 5e6)
    ].copy()
    y = y.merge(
        a[
            [
                "dt",
                "sector",
                "hot",
                "pre",
                "pre_rank",
                "advance",
                "pulse",
                "outlook",
                "future_flow",
            ]
        ],
        on=["dt", "sector"],
        validate="m:1",
    )
    y["relative"] = y.gain - y.advance
    y["pressure"] = y.lag_net / y.lag_gross.replace(0, np.nan)
    y["stock"] = (
        y.groupby("dt")[["relative", "strength", "cash5", "surge", "pressure"]]
        .rank(pct=True)
        .mean(axis=1)
    )
    y["score"] = 0.5 * y.stock + 0.5 * y.hot
    y["book"] = (
        y.px.between(2, 15)
        & (y.circ_mv < 1e6)
        & y.ts_code.str.endswith(".SZ")
        & (y.vr > 1.2)
        & (y.vr < 4.6)
    )
    return y


def pick(y, kind="heat", lo=0.02, hi=0.04, hot=0.8):
    base = y.gain.between(lo - 1e-10, hi + 1e-10)
    ok = base & ~y.sealed
    if kind == "edge":
        ok &= (y.edge > 0) & y.hot.ge(hot)
    elif kind == "confirm":
        ok = base & y.sealed & ~y.prior_seal & y.book & y.breakout_prev & (y.gap > 0)
    elif kind == "book":
        ok &= y.book & y.breakout
    elif kind == "stock":
        pass
    elif kind == "pre":
        ok &= y.pre_rank.ge(hot)
    elif kind == "model":
        ok &= (
            (y.outlook >= hot)
            & (y.future_flow >= 0.5)
            & (y.strength > 0)
            & (y.surge > 1)
        )
    elif kind == "heat":
        ok &= y.hot.ge(hot) & (y.strength > 0) & (y.surge > 1)
    else:
        raise ValueError(kind)
    col = "stock" if kind in ("stock", "pre") else "score"
    if kind == "edge":
        col = "edge"
    if kind == "model":
        y = y.assign(model=0.5 * y.stock + 0.25 * y.outlook + 0.25 * y.future_flow)
        col = "model"
    return (
        y[ok]
        .sort_values([col, "ts_code"], ascending=[False, True])
        .drop_duplicates("dt")
        .sort_values("dt")
    )


@dataclass
class Combined(pf.Overlay):
    added: frozenset = frozenset()
    size: float = 0.10
    smooth: bool = False

    def weight(self, code, d, dd):
        if self.smooth and code not in self.funds:
            return (
                super().weight(code, d, 0) * risk_scale(dd)
                if (code, d) not in self.added
                else self.size * risk_scale(dd)
            )
        if (code, d) in self.added:
            return self.size * (0.5 if dd <= -0.05 else 1)
        return super().weight(code, d, dd)


def extend(env, plans):
    days, market, minutes, _, _ = env
    idx = {d: i for i, d in enumerate(days)}
    wanted = {
        (r.ts_code, t)
        for plan in plans
        for r in plan.itertuples()
        for t in days[idx[r.dt] : idx[r.dt] + 46]
    }
    keys = pd.DataFrame(sorted(wanted), columns=["ts_code", "trade_date"])
    with connect(4) as c:
        c.register("keys_df", keys)
        c.read_parquet(str(RAW)).create_view("m")
        bars = c.execute(
            """select m.* from m join keys_df k on k.ts_code=m.ts_code and k.trade_date=m.day"""
        ).fetch_df()
        daily = c.execute(
            f"""select ts_code,trade_date,d.close,a.adj_factor,l.up_limit,l.down_limit
         from keys_df join {src("daily")} d using(ts_code,trade_date)
         join {src("adj_factor")} a using(ts_code,trade_date)
         join {src("stk_limit")} l using(ts_code,trade_date)"""
        ).fetchall()
    assert not bars.duplicated(["ts_code", "day", "minute_no"]).any()
    for r in bars.itertuples():
        minutes.setdefault((r.ts_code, r.day), {})[r.minute_no] = r
    for code, d, *vals in daily:
        market[code, d] = Bar(*vals, 0, 0, 0, 0)


def evaluate(
    env,
    base,
    o,
    plan,
    lo=0.02,
    hi=0.04,
    pol=Policy(),
    save=None,
    capital=50000,
    folder=OUT,
):
    days, m, p, risk, pred = env
    picks = {d: list(cs) for d, cs in base.items()}
    caps = {}
    times = {}
    ref = {}
    for r in plan.itertuples():
        if r.ts_code in picks.get(r.dt, []):
            continue
        picks.setdefault(r.dt, []).append(r.ts_code)
        caps[r.ts_code, r.dt] = floor(r.pre_close * (1 + hi) * 100 + 1e-7)
        ref[r.ts_code, r.dt] = r.pre_close
        times[r.ts_code, r.dt] = getattr(r, "decision", 35)
    overlay = replace(o, added=frozenset(caps))
    # Same veto exit as v4. On missing predictions use its sealed-close fallback.
    nav, orders = replay(
        days,
        m,
        p,
        picks,
        risk,
        pred,
        pol,
        "veto",
        True,
        capital,
        overlay=overlay,
        entry_caps=caps,
        entry_times=times,
        cache_horizon=45,
    )
    v = pd.DataFrame(nav)
    t = pd.DataFrame(orders)
    t["early"] = [(r.code, r.entry) in caps for r in t.itertuples()]
    new = t[t.early]
    buys = new[new.status.isin(["buy", "partial_buy"])]
    gain = [r.amount / r.qty / ref[r.code, r.day] - 1 for r in buys.itertuples()]
    if save:
        v.to_csv(folder / (save + "_nav.csv"), index=False)
        t.loc[buys.index, "actual_gain"] = gain
        t.to_csv(folder / (save + "_orders.csv"), index=False)
    pnl = (
        new[new.side == "sell"].groupby(["entry", "code"]).pnl.sum(min_count=1).dropna()
    )
    mark = 0.0
    if v.positions.iloc[-1]:
        outstanding = new[new.status.isin(["buy", "partial_buy"])]
        sold = set(zip(new.entry[new.status == "sell"], new.code[new.status == "sell"]))
        for row in outstanding.itertuples():
            entry, code = row.entry, row.code
            if (entry, code) in sold:
                continue
            g = new[(new.entry == entry) & (new.code == code)]
            bought = g[g.side == "buy"].qty.sum()
            left = bought - g[g.side == "sell"].qty.sum()
            if left > 0:
                b = next(m[code, d] for d in reversed(days) if (code, d) in m)
                cost = g[g.side == "buy"].iloc[0]
                mark += left * (
                    b.close * b.adj / m[code, entry].adj
                    - (cost.amount + cost.fee) / bought
                )
    half = v.groupby(
        v.day.str[:4] + (v.day.str[4:6] > "06").astype(int).astype(str)
    ).equity.last()
    h = half / half.shift(fill_value=capital) - 1
    monthly = v.groupby(v.day.str[:6]).equity.last()
    return dict(
        ret=v.equity.iloc[-1] / capital - 1,
        dd=v.dd.min(),
        exposure=(1 - v.cash / v.equity).mean(),
        signals=len(plan),
        fills=len(gain),
        inside=sum(lo - 1e-8 <= g <= hi + 1e-8 for g in gain),
        over=sum(g > hi + 1e-8 for g in gain),
        early_pnl=pnl.sum() + mark,
        realized=pnl.sum(),
        win=(pnl > 0).mean(),
        best3=pnl.nlargest(3).sum(),
        h1=h.iloc[0],
        h2=h.iloc[1],
        h3=h.iloc[2],
        positive=(monthly > monthly.shift(fill_value=capital)).sum(),
        stale=v.stale.sum(),
        open_end=v.positions.iloc[-1],
    )


def run():
    pool()
    x = pd.read_parquet(DATA)
    a = sector_models(sectors(x, calendar()), calendar())
    y = edge_fit(candidates(x, a), calendar())
    del x
    a = a[a.dt >= "20250701"]
    a.to_parquet(OUT / "sectors.parquet", index=False)
    y.to_parquet(OUT / "candidates.parquet", index=False)
    env, base, b, close = pf.prepare()
    o = Combined(
        b.roles, b.breadth, pf.rotation(close, env[0], stop=60), True, True, True
    )
    plans = {
        k: pick(y, k)
        for k in ["stock", "pre", "heat", "book", "confirm", "model", "edge"]
    }
    grid = {
        (l, h, g): pick(y, "heat", l, h, g)
        for l in [0.015, 0.02, 0.025]
        for h in [0.035, 0.04, 0.045]
        for g in [0.7, 0.8, 0.9]
    }
    mlgrid = {(l, h, g): pick(y, "model", l, h, g) for l, h, g in grid}
    extra = {
        (kind, l, h, g): pick(y, kind, l, h, g)
        for kind in ["edge", "pre"]
        for l, h, g in grid
    }
    extend(env, [*plans.values(), *grid.values(), *mlgrid.values(), *extra.values()])
    rows = []
    empty = y.head(0)
    for name, picks, overlay in [
        ("old", base, o),
        ("stock_old", base, replace(o, targets={})),
    ]:
        rows.append(dict(plan=name, **evaluate(env, picks, overlay, empty, save=name)))
    assert np.allclose(
        pd.read_csv(OUT / "old_nav.csv").equity,
        pd.read_csv(pf.OUT / "ma60_nav.csv").equity,
        rtol=0,
        atol=0.005,
    )
    for name, plan in plans.items():
        plan.to_csv(OUT / (name + "_signals.csv"), index=False)
        rows.append(dict(plan=name, **evaluate(env, base, o, plan, save=name)))
        rows.append(
            dict(
                plan=name + "_only",
                **evaluate(env, {}, replace(o, targets={}), plan, save=name + "_only"),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    print(df.round(4).to_string(index=False))
    trials = []
    for kind, group in [("heat", grid), ("model", mlgrid)]:
        for (l, h, g), plan in group.items():
            trials.append(
                dict(kind=kind, lo=l, hi=h, hot=g, **evaluate(env, base, o, plan, l, h))
            )
    for (kind, l, h, g), plan in extra.items():
        trials.append(
            dict(kind=kind, lo=l, hi=h, hot=g, **evaluate(env, base, o, plan, l, h))
        )
    grid_df = pd.DataFrame(trials)
    grid_df.to_csv(OUT / "grid.csv", index=False)
    stress = []
    for name, pol, capital in [
        ("base", Policy(), 50000),
        ("delay", Policy(delay=1), 50000),
        ("slip", Policy(slippage=0.003), 50000),
        ("thin", Policy(participation=0.001), 50000),
        ("adverse", Policy(adverse=True), 50000),
        ("20k", Policy(), 20000),
        ("100k", Policy(), 100000),
    ]:
        for key, plan in [
            ("old", empty),
            *plans.items(),
            ("peak", extra["pre", 0.025, 0.035, 0.9]),
        ]:
            lo, hi = (0.025, 0.035) if key == "peak" else (0.02, 0.04)
            stress.append(
                dict(
                    scenario=name,
                    plan=key,
                    **evaluate(
                        env,
                        base,
                        o,
                        plan,
                        lo,
                        hi,
                        pol,
                        capital=capital,
                        save="peak" if name == "base" and key == "peak" else None,
                    ),
                )
            )
    pd.DataFrame(stress).to_csv(OUT / "stress.csv", index=False)
    smooth = replace(o, smooth=True)
    alt = [dict(kind="old", **evaluate(env, base, smooth, empty))]
    for kind, group in [("heat", grid), ("model", mlgrid)]:
        for (l, h, g), plan in group.items():
            alt.append(
                dict(
                    kind=kind,
                    lo=l,
                    hi=h,
                    hot=g,
                    **evaluate(env, base, smooth, plan, l, h),
                )
            )
    for (kind, l, h, g), plan in extra.items():
        alt.append(
            dict(
                kind=kind, lo=l, hi=h, hot=g, **evaluate(env, base, smooth, plan, l, h)
            )
        )
    pd.DataFrame(alt).to_csv(OUT / "smooth.csv", index=False)
    report(df.set_index("plan"), grid_df, a, pd.DataFrame(stress))


SECTOR_COLS = [
    "volume",
    "pop",
    "breadth",
    "winners",
    "advance",
    "heavy",
    "n",
    "pulse",
    "pre",
    "pre_rank",
]


def sector_models(a, days):
    import lightgbm as lgb

    nxt = dict(zip(days, days[1:]))
    a["known"] = a.dt.map(nxt)
    z = a[["dt", "sector", "flow_rank"]].rename(
        columns={"dt": "known", "flow_rank": "next_flow"}
    )
    a = a.merge(z, on=["known", "sector"], how="left", validate="m:1")
    folds = []
    for month, test in a[a.dt >= "20250701"].groupby(a.dt.str[:6]):
        for key, target in [("outlook", "future_rank"), ("future_flow", "next_flow")]:
            tr = a[(a.known.fillna("99999999") < month + "01") & a[target].notna()]
            assert tr.known.max() < test.dt.min()
            model = lgb.LGBMRegressor(
                n_estimators=45,
                num_leaves=7,
                min_child_samples=120,
                learning_rate=0.04,
                reg_lambda=12,
                random_state=42,
                n_jobs=3,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
            model.fit(tr[SECTOR_COLS], tr[target])
            a.loc[test.index, key] = model.predict(test[SECTOR_COLS])
            folds.append(
                dict(month=month, target=target, last_label=tr.known.max(), n=len(tr))
            )
    pd.DataFrame(folds).to_csv(OUT / "folds.csv", index=False)
    for k in ["outlook", "future_flow"]:
        a[k] = a[k].groupby(a.dt).rank(pct=True)
    return a


EDGE_COLS = [
    "gain",
    "gap",
    "strength",
    "vr",
    "surge",
    "cash5",
    "circ_mv",
    "yesterday",
    "pressure",
    "hot",
    "pre_rank",
    "advance",
    "relative",
    "breakout",
    "pulse",
]


def edge_fit(y, days):
    """Forecast next open vs first tradable minute. Labels approximate costs; evaluation uses replay."""
    import lightgbm as lgb

    y = y[~y.sealed | y.dt.ge("20250701")].copy()
    y["known"] = y.dt.map(dict(zip(days, days[1:])))
    with connect(4) as c:
        c.execute("pragma disable_progress_bar")
        c.read_parquet(str(RAW)).create_view("bars")
        c.register("cand", y[["ts_code", "dt", "known", "px", "pre_close"]])
        labels = c.execute(
            f"""with buy as (select ts_code,dt,known,min_by(amount/vol,minute_no) cost
        from cand join bars using(ts_code) where day=dt and minute_no between 36 and 40 and vol>=20000
        and high<=least(px*1.01,pre_close*1.04)+.00001 and amount/vol between low-.005 and high+.005 group by 1,2,3),
        sells as (select ts_code,day,sum(amount)/sum(vol) as proceeds from bars where minute_no<=35
          group by 1,2 having count(*)=5 and sum(vol)>0),
        factors as materialized (select * from {src("adj_factor")} where trade_date>='20250201')
        select b.ts_code,b.dt,s.proceeds*f.adj_factor/(b.cost*a.adj_factor)-1-.006 as outcome from buy b
        join sells s on s.ts_code=b.ts_code and s.day=b.known
        join factors a on a.ts_code=b.ts_code and a.trade_date=b.dt
        join factors f on f.ts_code=b.ts_code and f.trade_date=b.known"""
        ).fetch_df()
    y = y.merge(labels, on=["ts_code", "dt"], how="left", validate="1:1")
    folds = []
    for month, test in y[y.dt >= "20250701"].groupby(y.dt.str[:6]):
        tr = y[
            ~y.sealed & (y.known.fillna("99999999") < month + "01") & y.outcome.notna()
        ]
        assert tr.known.max() < test.dt.min()
        m = lgb.LGBMRegressor(
            n_estimators=60,
            num_leaves=10,
            min_child_samples=120,
            learning_rate=0.045,
            reg_lambda=10,
            n_jobs=3,
            deterministic=True,
            force_col_wise=True,
            random_state=42,
            verbosity=-1,
        )
        m.fit(tr[EDGE_COLS], tr.outcome)
        y.loc[test.index, "edge"] = m.predict(test[EDGE_COLS])
        folds.append(dict(month=month, last=tr.known.max(), n=len(tr)))
    pd.DataFrame(folds).to_csv(OUT / "edge_folds.csv", index=False)
    return y[y.dt >= "20250701"].copy()


def risk_scale(dd):
    return 1 - 0.5 * min(1, max(0, (-dd - 0.03) / 0.04))


def report(df, grid, a, stress):
    names = dict(
        stock="只看个股",
        pre="盘前资金排序",
        heat="早盘热点",
        model="板块预测",
        edge="个股收益预测",
        book="书中条件前移",
        confirm="书中首板确认代理",
    )
    old = df.loc["old"]
    lines = [
        "# 早盘潜在龙头回测",
        "",
        "2025-07-01 至 2026-12-25，5 万元本金。对照为上一轮 60 日均线退出的股票与 ETF 组合。均为计费后的累计收益。",
        "",
        f"原组合收益 {old.ret:+.2%}，最大回撤 {old.dd:.2%}。在 {len(grid)} 组参数中，{(grid.ret>old.ret).sum()} 组跑赢原组合，{(grid.early_pnl>0).sum()} 组新增交易净损益为正。没有稳定的增量收益。",
        "",
        "## 09:35 涨幅 2% 至 4% 的信号",
        "",
        "单独运行不含原股票或 ETF。新增损益包含未平仓估值，成交笔数仅计新增交易，组合收益还受其他持仓变化影响。",
        "",
        "|方案|成交|区间内|新增损益（元）|单独运行|叠加后|组合回撤|2026 下半年|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in names.items():
        r = df.loc[key]
        lines.append(
            f"|{name}|{r.fills:.0f}|{r.inside:.0f}|{r.early_pnl:+,.2f}|{df.loc[key+'_only','ret']:+.2%}|{r.ret:+.2%}|{r.dd:.2%}|{r.h3:+.2%}|"
        )
    lines += [
        "",
        "## 板块预判",
        "",
        "每日横截面百分位越大越靠前。盘前只用历史，09:35 以后检验余下交易时段涨幅与次日大单资金强度。当日资金包含早盘，不能单独证明预测能力。",
        "",
        "|入选板块|当日资金百分位|09:35 至收盘涨幅百分位|次日资金百分位|",
        "|---|---:|---:|---:|",
    ]
    for col, name in [
        ("", "全样本"),
        ("pre_rank", "盘前前 20%"),
        ("hot", "热点前 20%"),
        ("outlook", "余下时段预测前 20%"),
        ("future_flow", "次日资金预测前 20%"),
    ]:
        z = a[a[col] >= 0.8] if col else a
        lines.append(
            f"|{name}|{z.flow_rank.mean():.2%}|{z.future_rank.mean():.2%}|{z.next_flow.mean():.2%}|"
        )
    s = pd.read_csv(OUT / "heat_signals.csv")
    t = pd.read_csv(OUT / "heat_orders.csv")
    z = t[t.early & t.side.eq("buy")].merge(
        s, left_on=["code", "day"], right_on=["ts_code", "dt"], validate="1:1"
    )
    lines += [
        "",
        "## 热点信号的实际去向",
        "",
        "|订单状态|数量|09:35 至收盘均涨幅|收盘封板比例|",
        "|---|---:|---:|---:|",
    ]
    for k, g in z.groupby("status"):
        lines.append(f"|{k}|{len(g)}|{g.later.mean():+.2%}|{g.hit.mean():.2%}|")
    lines += [
        "",
        "## 参数扰动",
        "",
        "下限 1.5%、2%、2.5%，上限 3.5%、4%、4.5%，板块排名取前 30%、20%、10%。最后一列用 3% 至 7% 回撤逐步减仓替代 5% 跳变。",
        "",
        "|方案|最低|中位|最高|跑赢次数|渐进减仓中位|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    smooth = pd.read_csv(OUT / "smooth.csv")
    for k, g in grid.groupby("kind"):
        lines.append(
            f"|{names[k]}|{g.ret.min():+.2%}|{g.ret.median():+.2%}|{g.ret.max():+.2%}|{(g.ret>old.ret).sum()}/27|{smooth[smooth.kind==k].ret.median():+.2%}|"
        )
    peak = stress[(stress.plan == "peak") & (stress.scenario == "base")].iloc[0]
    lines += [
        "",
        f"盘前组 2.5% 至 3.5%、前 10% 的组合收益 {peak.ret:+.2%}，新增交易自身损益 {peak.early_pnl:+,.2f} 元。以下逐笔比较原账户和这组账户的同一持仓。",
        "",
    ]
    for key in ["old", "peak"]:
        t = pd.read_csv(OUT / (key + "_orders.csv"))
        z = t[(t.entry == 20260408) & (t.code == "600743.SH")]
        lines.append(
            f"- {key} 组 20260408 的 600743.SH 买入 {z.iloc[0].qty:.0f} 股，目标权重 {z.iloc[0].weight:.0%}，实现损益 {z.pnl.sum():+,.2f} 元。"
        )
    lines += [
        "",
        "## 交易成本敏感性",
        "",
        "|情景|原组合|盘前组|热点组|盘前窄区间组|",
        "|---|---:|---:|---:|---:|",
    ]
    for key, g in stress.groupby("scenario"):
        q = g.set_index("plan").ret
        lines.append(f"|{key}|{q.old:+.2%}|{q.pre:+.2%}|{q.heat:+.2%}|{q.peak:+.2%}|")
    lines += [
        "",
        "样本中包含旧策略已使用的时期，不能当作独立验证。书中规则为量化近似，未使用新增竞价数据。详见 docs/early-flow.md。",
    ]
    (OUT / "早盘复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
