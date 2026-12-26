"""Book-based trading rules versus the frozen v4 account."""

from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from dh.data.duck import connect, src, DERIVED_DIR
from dh.research import early_models as timed, early_flow as early, portfolio as pf
from dh.sim.minute_fills import Policy, replay

OUT = DERIVED_DIR / "book_v7"
TAIL = OUT / "tail.parquet"
DATA = OUT / "universe.parquet"


def tail():
    OUT.mkdir(exist_ok=True)
    if TAIL.exists():
        return
    tmp = TAIL.with_suffix(".tmp")
    with connect(5) as c:
        c.execute(
            "pragma disable_progress_bar; set memory_limit='4GB';set preserve_insertion_order=false"
        )
        c.execute(
            f"""copy (select ts_code,replace(substr(trade_time,1,10),'-','') as dt,
         300+cast(substr(trade_time,15,2) as int) as minute_no,high,low,close,amount,vol
         from {src('stk_mins')} where freq='1min' and trade_time>='2025-07-01' and trade_time<'2026-12-26'
         and substr(trade_time,12,5) between '14:50' and '14:56' and (ts_code like '60%.SH' or ts_code like '00%.SZ'))
         to '{tmp.as_posix()}' (format parquet,compression zstd)"""
        )
    tmp.replace(TAIL)


def universe():
    OUT.mkdir(exist_ok=True)
    if DATA.exists():
        return
    tmp = DATA.with_suffix(".tmp")
    with connect(4) as c:
        c.execute(
            "pragma disable_progress_bar;set memory_limit='5GB';set max_temp_directory_size='8GB';set preserve_insertion_order=false"
        )
        c.read_parquet(str(early.DATA)).create_view("pool")
        c.read_parquet(str(timed.RAW)).create_view("m")
        c.execute(
            """create temp table red as select ts_code,dt,max(close) filter(minute_no=45) as px45,
            min(close) filter(minute_no>=43) as floor45,max(high) as high45
            from m where minute_no<=45 group by 1,2 having count(*)=15"""
        )
        c.execute(
            f"""create temp table hist as with raw as (
          select d.ts_code,d.trade_date,d.open,d.close,d.high,d.pct_chg,d.amount,
          d.close*a.adj_factor as price,d.high*a.adj_factor as peak,d.low*a.adj_factor as bottom,
          a.adj_factor as factor,b.volume_ratio,b.float_share,b.circ_mv,d.open/d.pre_close-1 as gap0,
          l.limit_times as streak,l.fd_amount,l.first_time,l.open_times
          from {src('daily')} d join {src('adj_factor')} a using(ts_code,trade_date)
          join {src('daily_basic')} b using(ts_code,trade_date)
          left join {src('limit_list_d')} l on d.ts_code=l.ts_code and d.trade_date=l.trade_date and l."limit"='U'
          where d.trade_date between '20241201' and '20261225' and (d.ts_code like '00%.SZ' or d.ts_code like '60%.SH'))
          select *,avg(price) over w5 as ma5,avg(price) over w10 as ma10,avg(price) over w20 as ma20,
          max(peak) over w20 as high20,min(bottom) over w20 as low20,
          max(peak) over w120 as high120,min(bottom) over w120 as low120,
          avg(price) over w20+2*stddev_pop(price) over w20 as boll,
          max(streak) over w10 as recent,count(streak) over w10 as nup,
          price/lag(price,5) over w-1 as change5,
          price/lag(price,10) over w-1 as change10,
          lag(price) over w as lag_px
          from raw window w as (partition by ts_code order by trade_date),
          w5 as (w rows between 4 preceding and current row),w10 as (w rows between 9 preceding and current row),
          w20 as (w rows between 19 preceding and current row),w120 as (w rows between 119 preceding and current row)"""
        )
        c.execute(
            """create temp table history as select *,lag(boll) over(partition by ts_code order by trade_date) as lag_boll from hist"""
        )
        c.execute(
            f"""create temp table ranking as with seats as (
          select ts_code,trade_date,reason,sum(buy) filter(where exalter like '%机构专用%')/nullif(sum(buy),0) as inst,
          max(buy)/nullif(sum(buy),0) as conc,arg_max(exalter,buy) as largest
          from {src('top_inst')} where side='0' and trade_date>='20250601' group by 1,2,3)
          select t.ts_code,t.trade_date,max(t.net_amount) as inflow,
           bool_or(s.inst>.1 and s.conc<=.3 and s.largest not like '%拉萨%') as balanced
          from {src('top_list')} t left join seats s using(ts_code,trade_date,reason)
          where t.trade_date>='20250601' and t.pct_change>0 and t.net_amount>0
            and (t.reason like '%涨幅%' or t.reason like '%换手%') group by 1,2"""
        )
        c.execute(
            f"""create temp table auction as select ts_code,trade_date,open as opening,vol,
           vol/nullif(avg(vol) over(partition by ts_code order by trade_date rows between 5 preceding and 1 preceding),0) as ratio
           from {src('stk_auction_o')} where trade_date between '20250601' and '20261225'
           and (ts_code like '00%.SZ' or ts_code like '60%.SH')"""
        )
        c.execute(
            f"""create temp table links as select distinct trade_date,con_code as ts_code,ts_code as theme
           from {src('kpl_concept_cons')} where trade_date>='20250601'"""
        )
        c.execute(
            """create temp table themes as with members as (
          select trade_date,theme,h.ts_code,h.circ_mv,h.streak,h.amount,h.pct_chg
          from history h join links using(trade_date,ts_code)),
          ranked as (select *,count(*) over w as members,count(streak) over w as boards,
            sum(amount) over w as turnover,avg(pct_chg) over w as rise,
            row_number() over(partition by trade_date,theme order by circ_mv,ts_code) as small
            from members window w as (partition by trade_date,theme)),
          scored as (select *,dense_rank() over(partition by trade_date order by boards desc,turnover desc,theme) as rk from ranked where members>=5 and boards>=2 and rise>0)
          select ts_code,trade_date,min(rk) as hot,min(small) filter(rk<=5) as small_rank
          from scored group by 1,2"""
        )
        c.execute("set disabled_optimizers='join_order,build_side_probe_side'")
        c.execute(
            f"""copy (select p.ts_code,p.dt,p.prev,p.sector,p.pre_close,p.px,p.hi,p.gain,p.cash5,p.sealed,p.prior_seal,
          h.streak,h.open_times,h.first_time,h.fd_amount,h.gap0,h.circ_mv,h.float_share,h.volume_ratio,h.close,
          h.price>h.boll as above,h.lag_px<=h.lag_boll as crossed,
          h.ma5>h.ma10 and h.ma10>h.ma20 and h.price>h.ma5 as trend,
          h.ma10/h.price*p.pre_close as ma10,h.ma20/h.price*p.pre_close as ma20,
          (h.open+h.close)/(2*h.close)*p.pre_close as midpoint,
          (h.price-h.low120)/nullif(h.high120-h.low120,0) as location,
          h.high20/h.low20-1 as width,h.change10,h.recent,h.nup,h.change5,h.pct_chg,
          a.opening/p.pre_close-1 as gap,a.vol,a.ratio,
          r.px45,r.floor45,r.high45,th.hot,th.small_rank,l.inflow,l.balanced
          from pool p join history h on h.ts_code=p.ts_code and h.trade_date=p.prev
          left join auction a on a.ts_code=p.ts_code and a.trade_date=p.dt
          left join themes th on th.ts_code=p.ts_code and th.trade_date=p.prev
          left join red r on r.ts_code=p.ts_code and r.dt=p.dt
          left join ranking l on l.ts_code=p.ts_code and l.trade_date=p.prev
          where p.dt>='20250701' order by p.dt,p.ts_code) to '{tmp.as_posix()}' (format parquet,compression zstd)"""
        )
    tmp.replace(DATA)


LABELS = {
    "reversal": "急跌反转",
    "breakout": "放量突破",
    "monster": "低价小盘首板",
    "leader": "强首板接力",
    "relay": "连板龙头",
    "attack": "早盘冲首板",
    "pullback": "N 字反包",
    "bottom": "低位补涨",
    "gap": "竞价高开",
    "seats": "龙虎榜跟踪",
}
SWINGS = {"pullback", "bottom"}


def factors(x):
    assert not x.duplicated(["ts_code", "dt"]).any()
    x = x.copy()
    x["time"] = pd.to_numeric(x.first_time, errors="coerce")
    x["main"] = x.hot.le(5)
    x["first"] = x.sealed & x.streak.eq(1) & ~x.prior_seal.fillna(True)
    x["sealed_count"] = x.groupby(["dt", "sector"]).sealed.transform("sum")
    x["active"] = x["main"] | x.sealed_count.ge(3)
    x["good_open"] = x.gap.between(0.03 - 1e-9, 0.05 + 1e-9)
    x["speed"] = (0.1 - x.gap0).clip(lower=0.001) / (
        (x.time // 10000 - 9) * 60 + x.time // 100 % 100 - 30
    ).clip(lower=1)
    x["strength"] = (
        x.groupby("dt")[["speed", "fd_amount", "gap0"]]
        .rank(pct=True)
        .mean(axis=1)
        .fillna(0)
    )
    x["bulk"] = x.vol > 100 * np.select(
        [x.float_share <= v for v in [3000, 6000, 10000, 20000, 40000, 60000, 100000]],
        [500, 1000, 2000, 3000, 4000, 5000, 6000],
        default=10000,
    )
    x["vol_rank"] = x.groupby("dt").ratio.rank(ascending=False, method="first")
    ind = x.groupby(["dt", "sector"]).gap.agg(["mean", "size"]).reset_index()
    ind = ind[ind["size"] >= 8].copy()
    ind["ind_rank"] = ind.groupby("dt")["mean"].rank(ascending=False, method="min")
    x = x.merge(
        ind[["dt", "sector", "ind_rank"]],
        on=["dt", "sector"],
        how="left",
        validate="m:1",
    )
    x["value"] = x.groupby("dt").cash5.rank(pct=True)
    x["lhb_group"] = x.inflow.notna().groupby([x.dt, x.sector]).transform("sum")
    x["score"] = (
        x.strength
        + x.active.astype(float)
        + x.good_open.astype(float)
        + x.value
        + 0.5 * x.trend
        + 0.5 * x.above
        + 0.5 * x.inflow.notna()
    )
    return x


def screen(x, gap=0.01, band=0.02, vr=1.2, top=5):
    g = x.gap.ge(gap - 1e-9) & x.gain.gt(0)
    red = x.gap.lt(0) & x.floor45.gt(x.pre_close) & x.high45.lt(x.pre_close * 1.099)
    intact = ~((x.hi >= x.pre_close * 1.099) & (x.gain <= 0.05))
    strict = (
        x["first"]
        & x.close.between(2, 15)
        & (x.circ_mv < 1e6)
        & x.above
        & x.ts_code.str.endswith(".SZ")
        & (x.volume_ratio > vr)
        & (x.volume_ratio < 4.6)
    )
    theme = x.hot.le(top)
    masks = {
        "reversal": (x.location < 0.35)
        & (x.change10 < -0.06)
        & (x.pct_chg > 3)
        & (x.gap0 < 0.01)
        & (x.volume_ratio > 1.5)
        & (x.px > x.midpoint)
        & (x.gain > 0),
        "breakout": x.above
        & x.crossed
        & ~x.sealed
        & (x.volume_ratio >= 1.5)
        & (x.pct_chg >= 4)
        & (x.location < 0.75)
        & x.active
        & g,
        "monster": strict & (g | red),
        "leader": x["first"]
        & x.time.le(103000)
        & x.active
        & x.fd_amount.gt(0)
        & x.open_times.le(2)
        & g,
        "relay": x.streak.between(2, 3) & x.active & x.gain.ge(0.07) & x.gap.gt(0),
        "attack": ~x.sealed
        & x.gain.ge(0.07)
        & x.active
        & x.above.eq(False)
        & (x.px > x.ma20)
        & x.location.lt(0.75)
        & x.value.ge(0.9),
        "pullback": theme
        & x.recent.between(1, 3)
        & x.nup.between(1, 3)
        & ~x.sealed
        & x.pct_chg.lt(0)
        & (x.location < 0.7)
        & x.close.le(15)
        & ((x.px / x.ma10 - 1).abs() <= band)
        & (x.px >= x.ma20),
        "bottom": theme
        & x.small_rank.le(10)
        & x.change10.abs().le(0.05)
        & x.width.le(0.15)
        & (x.location <= 0.45)
        & (x.px >= x.ma20 * 0.98)
        & ~x.sealed,
        "gap": x.vol_rank.le(50)
        & x.gap.between(0.02 - 1e-9, 0.05 + 1e-9)
        & x.ind_rank.le(5)
        & x.bulk
        & x.trend
        & x.gain.gt(0),
        "seats": x.balanced.eq(True) & (x.lhb_group >= 2) & x.active & g,
    }
    all_rules = []
    for name, mask in masks.items():
        a = x.loc[
            mask & intact,
            [
                "dt",
                "ts_code",
                "score",
                "midpoint",
                "ma20",
                "active",
                "crossed",
                "circ_mv",
                "vol",
                "float_share",
                "gap",
                "gain",
                "hi",
                "pre_close",
            ],
        ].copy()
        a["rule"] = name
        a["decision"] = np.where((name == "monster") & (a.gap < 0), 45, 35)
        if name == "monster":
            a["score"] += a.crossed.astype(float) + a.circ_mv.lt(5e5)
        if name == "gap":
            a["score"] += a.vol / a.float_share / 10000
        if name == "bottom":
            a["score"] -= a.circ_mv / 1e6
        all_rules.append(a)
    return pd.concat(all_rules, ignore_index=True).sort_values(
        ["dt", "decision", "score", "ts_code"], ascending=[True, True, False, True]
    )


def choose(signals, rule=None, count=1):
    z = signals if rule is None else signals[signals.rule == rule]
    return z.drop_duplicates(["dt", "ts_code"]).groupby("dt").head(count)


RANGE = OUT / "high1450.parquet"


def cutoff_high():
    if RANGE.exists():
        return
    tmp = RANGE.with_suffix(".tmp")
    with connect(5) as c:
        c.execute(
            "pragma disable_progress_bar;set memory_limit='4GB';set preserve_insertion_order=false"
        )
        c.execute(
            f"""copy (select ts_code,replace(substr(trade_time,1,10),'-','') as dt,max(high) as seen
           from {src('stk_mins')} where trade_time>='2025-07-01' and trade_time<'2026-12-26' and freq='1min'
           and substr(trade_time,12,5) between '09:31' and '14:50' and (ts_code like '00%.SZ' or ts_code like '60%.SH')
           group by 1,2) to '{tmp.as_posix()}' (format parquet,compression zstd)"""
        )
    tmp.replace(RANGE)


def opening_signals(x):
    # Compare a post-auction order using only yesterday's setup and opening data.
    conditions = (
        x["first"]
        & x.close.between(2, 15)
        & (x.circ_mv < 1e6)
        & x.above
        & x.ts_code.str.endswith(".SZ")
        & (x.volume_ratio > 1.2)
        & (x.volume_ratio < 4.6)
    )
    hot = (
        x.vol_rank.le(50)
        & x.gap.between(0.02 - 1e-9, 0.05 + 1e-9)
        & x.ind_rank.le(5)
        & x.bulk
        & x.trend
    )
    leader = (
        x["first"]
        & x.time.le(103000)
        & x.active
        & x.fd_amount.gt(0)
        & x.open_times.le(2)
    )
    q = x[(conditions | hot | leader) & (x.gap >= 0.01 - 1e-9)].copy()
    q["rule"] = np.select(
        [conditions.loc[q.index], hot.loc[q.index]],
        ["monster", "gap"],
        default="leader",
    )
    q["decision"] = 30
    q["score"] = (
        q.strength
        + q.active.astype(float)
        + q.good_open.astype(float)
        + q.ratio.groupby(q.dt).rank(pct=True)
    )
    q["ref"] = q.pre_close * (1 + q.gap)
    return q[
        ["ts_code", "dt", "score", "decision", "rule", "ref", "active", "midpoint"]
    ].sort_values(["dt", "score", "ts_code"], ascending=[True, False, True])


def sleeves(s):
    # Two independent daily slots. The 09:45 recovery rule cannot pre-empt an earlier signal.
    swing = s.rule.isin(SWINGS)
    return pd.concat([choose(s[~swing]), choose(s[swing])]).drop_duplicates(
        ["dt", "ts_code"]
    )


def market_data(env, plans, x):
    timed.paths(env, plans)
    # Synthetic reference only. Orders never fill from it.
    from types import SimpleNamespace

    for plan in plans:
        if "ref" in plan:
            for r in plan[plan.decision == 30].itertuples():
                env[2].setdefault((r.ts_code, r.dt), {})[30] = SimpleNamespace(
                    close=r.ref
                )
    days = env[0]
    idx = {d: i for i, d in enumerate(days)}
    signals = pd.concat([q[["ts_code", "dt"]] for q in plans]).drop_duplicates()
    keys = pd.DataFrame(
        sorted(
            {
                (c, t)
                for c, d in signals.itertuples(index=False, name=None)
                for t in days[idx[d] : idx[d] + 7]
            }
        ),
        columns=["ts_code", "dt"],
    )
    with connect(3) as c:
        c.register("wanted", keys)
        c.read_parquet(str(TAIL)).create_view("bars")
        c.read_parquet(str(RANGE)).create_view("ranges")
        bars = c.execute(
            "select * from bars semi join wanted using(ts_code,dt)"
        ).fetch_df()
        seen = c.execute(
            "select * from ranges semi join wanted using(ts_code,dt)"
        ).fetchall()
    assert not bars.duplicated(["ts_code", "dt", "minute_no"]).any()
    for r in bars.itertuples():
        env[2].setdefault((r.ts_code, r.dt), {})[r.minute_no] = r
    stop = x.merge(keys, on=["ts_code", "dt"], validate="1:1")
    return {(c, d): v for c, d, v in seen}, {
        (r.ts_code, r.dt): r.ma20 for r in stop.itertuples()
    }


@dataclass
class BookOverlay(pf.Overlay):
    rules: dict = None
    backing: frozenset = frozenset()
    cut: float = 1.0
    size: float = 0.2

    def weight(self, code, d, dd):
        if code in self.funds:
            return self.fund_weight
        signal = self.rules.get((code, d))
        if signal is not None:
            return self.size * (1 if self.breadth[d] >= 0.5 and signal.active else 0.5)
        w = super().weight(code, d, dd)
        return w if (code, d) in self.backing else w * self.cut


def sell_clock(rules, seen, ma):
    def sell(code, d, age, pos, b, path, sealed):
        signal = rules.get((code, pos["entry"]))
        if signal is None:
            return None
        if not b or not path:
            return 31 if age >= 4 else 0
        if age >= 5:
            return 31
        morning = path.get(35)
        late = path.get(350)
        if signal.rule in ("reversal", "breakout"):
            if morning:
                if morning.close * b.adj < signal.midpoint * pos["adj"]:
                    return 36
                if (
                    morning.close * b.adj * pos["qty"]
                    >= 1.15 * pos["cost"] * pos["adj"]
                ):
                    return 36
            return 351 if age >= 4 else 0
        if signal.rule not in SWINGS:
            # Relay: only continue a sealed run. Stop at the reference candle midpoint.
            if not sealed:
                return 31
            if morning and (
                morning.close * b.adj < signal.midpoint * pos["adj"]
                or morning.close < b.up - 0.005
            ):
                return 36
            if late and late.close < b.up - 0.005:
                return 351
            return 0
        if signal.rule == "bottom" and sealed:
            return 36
        guard = ma.get((code, d))
        if morning and guard and morning.close < guard:
            return 36
        if age >= 4:
            return 351
        if late and guard and late.close < guard:
            return 351
        if (
            signal.rule == "pullback"
            and late
            and seen.get((code, d), 0) >= b.up - 0.005
            and late.close < b.up - 0.005
        ):
            return 351
        return 0

    return sell


def simulate(
    ctx,
    mode,
    s,
    targets,
    policy=Policy(),
    size=0.2,
    capital=50000,
    cut=0.5,
    save=None,
    omit=(),
    single=False,
    standard=False,
    gate=True,
):
    env, base, proto, seen, ma = ctx
    days, m, p, risk, pred = env
    picks = {} if mode == "book" else {d: list(cs) for d, cs in base.items()}
    rules = {}
    if mode in ("book", "add"):
        for r in (choose(s) if single else sleeves(s)).itertuples():
            if r.ts_code not in picks.get(r.dt, []):
                rules[r.ts_code, r.dt] = r
                picks.setdefault(r.dt, []).append(r.ts_code)
    if omit:
        picks = {d: [c for c in cs if (d, c) not in omit] for d, cs in picks.items()}
    backing = frozenset(zip(s.ts_code[s.decision == 35], s.dt[s.decision == 35]))
    o = BookOverlay(
        proto.roles,
        proto.breadth,
        targets,
        True,
        True,
        True,
        rules=rules,
        backing=backing,
        cut=cut if mode == "blend" else 1,
        size=size,
    )
    clocks = {k: v.decision for k, v in rules.items()}
    nav, orders = replay(
        days,
        m,
        p,
        picks,
        risk,
        pred,
        policy,
        "veto",
        gate,
        capital,
        overlay=o,
        entry_times=clocks,
        exit_clock=None if standard else sell_clock(rules, seen, ma),
        cache_horizon=45,
    )
    v = pd.DataFrame(nav)
    t = pd.DataFrame(orders)
    t["rule"] = [
        (
            rules[r.code, r.entry].rule
            if (r.code, r.entry) in rules
            else "ETF" if r.code in pf.FUNDS else "original"
        )
        for r in t.itertuples()
    ]
    t["confirmed"] = [(r.code, r.entry) in backing for r in t.itertuples()]
    if save:
        v.to_csv(OUT / f"{save}_nav.csv", index=False)
        t.to_csv(OUT / f"{save}_orders.csv", index=False)
    st = t[(t.rule != "ETF") & (t.side == "sell")]
    sold = st[st.status == "sell"].set_index(["entry", "code"]).index
    pnl = st.groupby(["entry", "code"]).pnl.sum().reindex(sold)
    half = v.groupby(
        v.day.str[:4] + (v.day.str[4:6] > "06").astype(int).astype(str)
    ).equity.last()
    h = half / half.shift(fill_value=capital) - 1
    monthly = v.groupby(v.day.str[:6]).equity.last()
    return (
        dict(
            ret=v.equity.iloc[-1] / capital - 1,
            dd=v.dd.min(),
            h1=h.iloc[0],
            h2=h.iloc[1] if len(h) > 1 else np.nan,
            h3=h.iloc[2] if len(h) > 2 else np.nan,
            exposure=(1 - v.cash / v.equity).mean(),
            closed=len(pnl),
            win=(pnl > 0).mean(),
            fees=t.fee.sum(),
            stock_pnl=st.pnl.sum(),
            book_pnl=st[st.rule != "original"].pnl.sum(),
            open_end=v.positions.iloc[-1],
            stale=v.stale.sum(),
            positive=(monthly > monthly.shift(fill_value=capital)).sum(),
            end=v.equity.iloc[-1],
        ),
        pnl,
    )


def run():
    universe()
    tail()
    cutoff_high()
    env, base, b, close = pf.prepare()
    targets = pf.rotation(close, env[0], stop=60)
    x = factors(pd.read_parquet(DATA))
    s = screen(x)
    s.to_csv(OUT / "signals.csv", index=False)
    variants = {
        name: screen(x, **kw)
        for name, kw in [
            ("gap05", dict(gap=0.005)),
            ("gap15", dict(gap=0.015)),
            ("narrow", dict(band=0.015)),
            ("wide", dict(band=0.025)),
            ("vr10", dict(vr=1.0)),
            ("vr14", dict(vr=1.4)),
            ("top3", dict(top=3)),
            ("top7", dict(top=7)),
        ]
    }
    at_open = opening_signals(x)
    seen, ma = market_data(env, [s, *variants.values(), at_open], x)
    del x
    ctx = env, base, b, seen, ma
    rows = []
    for name in ("original", "book", "blend", "add"):
        for etf in (False, True):
            tag = name + ("_etf" if etf else "")
            tt = targets if etf else {}
            r, pnl = simulate(ctx, name, s, tt, save=tag)
            for n in (1, 3):
                r["omit" + str(n)] = simulate(
                    ctx, name, s, tt, omit=set(pnl.nlargest(n).index)
                )[0]["ret"]
            rows.append(dict(plan=tag, **r))
    for k in LABELS:
        q = s[s.rule == k]
        r, _ = simulate(ctx, "book", q, {}, save=k)
        rows.append(dict(plan=k, **r))
    for label, signals in [
        ("open", at_open),
        ("open_monster", at_open[at_open.rule == "monster"]),
        ("open_gap", at_open[at_open.rule == "gap"]),
    ]:
        rows.append(
            dict(plan=label, **simulate(ctx, "book", signals, {}, save=label)[0])
        )
    for label, props in [
        ("book_single", dict(single=True)),
        ("book_standard", dict(standard=True)),
        ("book_half", dict(size=0.1)),
    ]:
        rows.append(dict(plan=label, **simulate(ctx, "book", s, {}, **props)[0]))
    for etf in (False, True):
        rows.append(
            dict(
                plan="uniform_half" + ("_etf" if etf else ""),
                **simulate(ctx, "blend", s.head(0), targets if etf else {})[0],
            )
        )
        name = "confirm_only" + ("_etf" if etf else "")
        rows.append(
            dict(
                plan=name,
                **simulate(ctx, "blend", s, targets if etf else {}, cut=0, save=name)[
                    0
                ],
            )
        )
    results = pd.DataFrame(rows).set_index("plan")
    print(results.round(4).to_string(), flush=True)
    results.to_csv(OUT / "summary.csv")
    for name, ref in [("original", "stock"), ("original_etf", "ma60")]:
        assert np.allclose(
            pd.read_csv(OUT / f"{name}_nav.csv").equity,
            pd.read_csv(pf.OUT / f"{ref}_nav.csv").equity,
            rtol=0,
            atol=0.005,
        )

    stress = []
    for scenario, opts in [
        ("base", {}),
        ("delay", dict(policy=Policy(delay=1))),
        ("slip", dict(policy=Policy(slippage=0.003))),
        ("thin", dict(policy=Policy(participation=0.001))),
        ("adverse", dict(policy=Policy(adverse=True))),
        ("20k", dict(capital=20000)),
        ("100k", dict(capital=100000)),
        ("standard", dict(standard=True)),
        ("single", dict(single=True)),
        ("half", dict(size=0.10)),
        ("ungated", dict(gate=False)),
        ("cut25", dict(cut=0.25)),
        ("cut75", dict(cut=0.75)),
    ]:
        for name in ["original", "book", "blend", "add"]:
            stress.append(
                dict(
                    scenario=scenario,
                    plan=name,
                    **simulate(ctx, name, s, targets, **opts)[0],
                )
            )
    pd.DataFrame(stress).to_csv(OUT / "stress.csv", index=False)
    sensitivity = []
    for key, signals in variants.items():
        for name in ("book", "blend", "add"):
            sensitivity.append(
                dict(variant=key, plan=name, **simulate(ctx, name, signals, targets)[0])
            )
    pd.DataFrame(sensitivity).to_csv(OUT / "sensitivity.csv", index=False)
    # Reset cash each half-year; no carried positions at the start.
    periods = []
    for period, start, end in [
        ("25H2", "20250701", "20251231"),
        ("26H1", "20260101", "20260630"),
        ("26H2", "20260701", "20261225"),
    ]:
        span = [d for d in env[0] if start <= d <= end]
        sub = ((span, *env[1:]), *ctx[1:])
        for name in ["original", "book", "blend", "add"]:
            row, _ = simulate(sub, name, s, targets)
            periods.append(dict(period=period, plan=name, ret=row["ret"], dd=row["dd"]))
    pd.DataFrame(periods).to_csv(OUT / "restarts.csv", index=False)

    report()


def report():
    df = pd.read_csv(OUT / "summary.csv", index_col="plan")
    aliases = {
        "original": "原版",
        "book": "书本量化版",
        "blend": "混合版（调仓）",
        "add": "混合版（加单）",
    }
    lines = [
        "# 同花顺短线方法对照回测",
        "",
        "2025-07-01 至 2026-12-25，初始资金 50,000 元。收益按日盯市、扣费、未年化。股票平仓数与胜率按完整交易统计，期末未平仓计入净值。原版为 v4 股票策略，ETF 对照统一用 60 日均线退出。",
        "",
    ]
    for suffix, title in [("", "仅股票"), ("_etf", "各自搭配同一 ETF 策略")]:
        lines += [
            "## " + title,
            "",
            "|版本|收益|最大回撤|期末资金（元）|股票平仓|股票胜率|平均仓位|总费用（元）|期末持仓数|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, label in aliases.items():
            r = df.loc[name + suffix]
            lines.append(
                f"|{label}|{r.ret:+.2%}|{r.dd:.2%}|{r.end:,.2f}|{r.closed:.0f}|{r.win:.2%}|{r.exposure:.2%}|{r.fees:,.2f}|{r.open_end:.0f}|"
            )
        lines += [
            "",
            "|版本|2025 下半年|2026 上半年|2026 下半年|去掉最大股票赢家|去掉前三股票赢家|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, label in aliases.items():
            r = df.loc[name + suffix]
            lines.append(
                f"|{label}|{r.h1:+.2%}|{r.h2:+.2%}|{r.h3:+.2%}|{r.omit1:+.2%}|{r.omit3:+.2%}|"
            )
        lines += [""]
    lines += [
        "股票和 ETF 共用现金。调仓版仅在原信号未获书中规则确认时减半。加单版在原版之外增加书中信号。移除赢家后从头重跑，ETF 交易不参与剔除。",
        "",
        "## 分战法独立运行",
        "",
        "|规则|收益|最大回撤|已平仓|胜率|",
        "|---|---:|---:|---:|---:|",
    ]
    for k, name in {
        **LABELS,
        "open_monster": "低价首板开盘后尝试",
        "open_gap": "高开股开盘后尝试",
        "book_single": "全书每日仅一单",
        "book_standard": "书本选股配原卖出",
        "book_half": "书本仓位减半",
        "uniform_half": "原股票统一减半",
        "confirm_only": "只买双方重合信号",
    }.items():
        r = df.loc[k]
        lines.append(f"|{name}|{r.ret:+.2%}|{r.dd:.2%}|{r.closed:.0f}|{r.win:.2%}|")
    lines += [
        "",
        f"含 ETF 对照中，原版股票一律减半收益 {df.loc['uniform_half_etf','ret']:+.2%}，按书中确认调仓收益 {df.loc['blend_etf','ret']:+.2%}。",
    ]
    t = pd.read_csv(OUT / "book_orders.csv")
    pnl = t[t.side == "sell"].groupby("rule").pnl.sum().sort_values()
    lines += [
        "",
        "## 书本股票账户的损益来源",
        "",
        "独立运行与同时运行的信号会竞争资金。以下按合并后的实际卖出记录归类，含部分卖出，不含未实现损益。",
        "",
        "|规则|已实现净损益（元）|",
        "|---|---:|",
    ]
    for name in LABELS:
        lines.append(f"|{LABELS[name]}|{pnl.get(name,0):+,.2f}|")
    lines += [
        "",
        "## 成交偏差",
        "",
        "封板率为选出后当天收盘仍封涨停的比例。未成交股的收盘状态只用于事后诊断。",
        "",
        "|战法|状态|次数|收盘封板数|封板率|",
        "|---|---|---:|---:|---:|",
    ]
    observed = pd.read_parquet(early.DATA, columns=["dt", "ts_code", "hit"])
    names = {
        "buy": "成交含部分",
        "risk": "情绪过滤",
        "sealed_935": "观察时封板",
        "unfilled": "未满足成交条件",
        "held_or_full": "持仓限制",
        "cash_or_lot": "资金不足一手",
    }
    for name, label in [
        ("book", "书本合并"),
        ("monster", "低价小盘首板"),
        ("open_monster", "开盘后尝试"),
    ]:
        q = pd.read_csv(OUT / f"{name}_orders.csv", dtype={"day": str})
        q = q[q.side == "buy"].merge(
            observed,
            left_on=["day", "code"],
            right_on=["dt", "ts_code"],
            validate="m:1",
        )
        for status, g in q.groupby(q.status.replace("partial_buy", "buy")):
            lines.append(
                f"|{label}|{names[status]}|{len(g)}|{g.hit.sum()}|{g.hit.mean():.2%}|"
            )
    for f, field, title in [
        ("stress", "scenario", "成本、资金与规则压力测试"),
        ("sensitivity", "variant", "书本参数邻域"),
        ("restarts", "period", "每半年重新以 5 万元空仓启动"),
    ]:
        q = pd.read_csv(OUT / (f + ".csv")).pivot(
            index=field, columns="plan", values="ret"
        )
        lines += [
            "",
            "## " + title + "（含 ETF）",
            "",
            "|场景|原版|书本版|混合调仓|混合加单|",
            "|---|---:|---:|---:|---:|",
        ]
        labels = {
            "base": "正常",
            "delay": "延后一分钟",
            "thin": "参与率 0.1%",
            "adverse": "分钟高买低卖",
            "slip": "滑点 0.3%",
            "standard": "原卖出",
            "single": "书本每日一单",
            "half": "书本仓位减半",
            "ungated": "取消情绪过滤",
            "cut25": "未确认留 25%",
            "cut75": "未确认留 75%",
            "gap05": "高开 0.5%",
            "gap15": "高开 1.5%",
            "wide": "均线带 2.5%",
            "narrow": "均线带 1.5%",
            "vr10": "量比下限 1.0",
            "vr14": "量比下限 1.4",
            "top3": "题材前三",
            "top7": "题材前七",
        }
        for k, row in q.iterrows():
            lines.append(
                f"|{labels.get(k,k)}|"
                + "|".join(
                    f"{row.get(n,df.loc['original_etf','ret']):+.2%}" for n in aliases
                )
                + "|"
            )
    lines += [
        "",
        "条件和非数值描述的近似方式见 docs/book-study.md。测试来自同一历史区间，未使用独立新行情。未接入动态竞价快照。",
    ]
    (OUT / "书本策略复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
