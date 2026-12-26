"""Point-in-time early entry experiment. Daily pool from early_flow, no auction path."""

from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from dh.data.duck import connect, src, DERIVED_DIR
from dh.research import early_flow as early, portfolio as pf
from dh.research.sell_open import calendar
from dh.sim.minute_fills import Policy, replay

OUT = DERIVED_DIR / "timed_v6"
RAW = OUT / "opening.parquet"
TIMES = (35, 45, 60)
START = "20250701"
HOLD = "20260701"


def build():
    OUT.mkdir(exist_ok=True)
    if RAW.exists():
        return
    tmp = RAW.with_suffix(".tmp")
    with connect(5) as c:
        c.execute(
            "pragma disable_progress_bar;set memory_limit='4GB'; set preserve_insertion_order=false"
        )
        c.execute(
            f"""copy (select ts_code,replace(substr(trade_time,1,10),'-','') as dt,
          (cast(substr(trade_time,12,2) as int)-9)*60+cast(substr(trade_time,15,2) as int) as minute_no,
          high,low,close,amount,vol from {src('stk_mins')} where freq='1min' and trade_time>='2025-02-01'
          and trade_time<'2026-12-26' and substr(trade_time,12,5) between '09:31' and '10:30'
          and (ts_code like '60%.SH' or ts_code like '00%.SZ'))
          to '{tmp.as_posix()}' (format parquet,compression zstd)"""
        )
    tmp.replace(RAW)


def snapshots():
    build()
    with connect(5) as c:
        c.execute(
            "pragma disable_progress_bar;set memory_limit='5GB';set preserve_insertion_order=false;set max_temp_directory_size='8GB'"
        )
        c.read_parquet(str(RAW)).create_view("m")
        c.read_parquet(str(early.DATA)).create_view("pool")
        c.execute(
            f"""create temp table concept as select distinct trade_date,con_code,ts_code as theme
        from {src('kpl_concept_cons')} where trade_date>='20250201'"""
        )
        c.execute(
            f"""create temp table refs as
        select ts_code,trade_date,up_limit,adj_factor from {src('stk_limit')} l join {src('adj_factor')} a
        using(ts_code,trade_date) where trade_date between '20250201' and '20261225'"""
        )
        cal = calendar()
        dates = pd.DataFrame(dict(dt=cal[:-1], known=cal[1:]))
        c.register("dates", dates)
        c.execute(
            """create temp table morning as select ts_code,dt,sum(amount)/sum(vol) as pxnext
        from m where minute_no<=35 group by 1,2 having count(*)=5 and sum(vol)>0"""
        )
        for t in TIMES:
            path = OUT / f"s{t}.parquet"
            if path.exists():
                continue
            tmp = path.with_suffix(".tmp")
            # Close-location weighted turnover approximates directional pressure, not signed trades.
            c.execute(
                f"""create or replace temp table snap as with r as (
              select *,amount*coalesce((2*close-high-low)/nullif(high-low,0),0) as pressure
              from m where minute_no<={t+30})
              select ts_code,dt,max(close) filter(minute_no={t}) as lastpx,
              max(high) filter(minute_no<={t}) as peak,min(low) filter(minute_no<={t}) as bottom,
              sum(amount) filter(minute_no<={t}) as cash_now,sum(vol) filter(minute_no<={t}) as units,
              sum(pressure) filter(minute_no<={t}) as force_now,
              sum(pressure) filter(minute_no between {t-4} and {t}) as force5,
              sum(amount) filter(minute_no between {t-4} and {t}) as amt5,
              sum(pressure) filter(minute_no between {t+1} and {t+5}) as f5,
              sum(pressure) filter(minute_no between {t+1} and {t+15}) as f15,
              sum(pressure) filter(minute_no>{t}) as f30,
              count(*) filter(minute_no>{t}) as later_n,
              sum(amount) filter(minute_no between {t+1} and {t+5})/
              nullif(sum(vol) filter(minute_no between {t+1} and {t+5}),0) as buy_proxy
              from r group by 1,2 having count(*) filter(minute_no<={t})={t-30}
              and count(distinct minute_no) filter(minute_no<={t})={t-30} and cash_now>0 and units>0"""
            )
            c.execute(
                f"""create or replace temp table base as select p.ts_code,p.dt,p.prev,p.sector,p.sealed,p.pre_close,p.yesterday,
            p.gap,p.circ_mv,p.breakout_prev,p.lag_net/nullif(p.lag_gross,0) as lag_flow,p.vr,p.surge,p.gain as opening_gain,
            s.lastpx/p.pre_close-1 as gain,s.lastpx*s.units/s.cash_now-1 as distance,s.lastpx/s.peak-1 as retreat,
            (s.peak-s.bottom)/p.pre_close as spread,s.cash_now,s.force_now/s.cash_now as pressure,
            s.force5/nullif(s.amt5,0) as recent,s.amt5/s.cash_now as burst,
            s.cash_now/(10000*p.circ_mv) as turn,abs(s.lastpx/p.pre_close-1)*1e7/s.cash_now as illiq,
            s.peak,l.up_limit, p.hit::int as launch,
            case when s.later_n=30 then ((s.f5>0)::int+(s.f15>0)::int+(s.f30>0)::int>=2)::int end as persistence,
            ((p.px*(1+p.later)/s.lastpx-1)<=-.02)::int as failure,
            p.px*(1+p.later)/s.lastpx-1 as remain,s.buy_proxy,l.adj_factor
            from snap s join pool p using(ts_code,dt)
            join refs l on s.ts_code=l.ts_code and s.dt=l.trade_date"""
            )
            c.execute(
                """create or replace temp table peers as with linked as (
             select b.ts_code,b.dt,k.theme,b.gain,b.pressure,b.cash_now
             from base b join concept k on b.prev=k.trade_date and b.ts_code=k.con_code),
             stats as (select ts_code,dt,theme,count(*) over w-1 as n,
             sum(gain) over w-gain as other_gain,sum(pressure) over w-pressure as other_pressure,
             sum((gain>.02)::int) over w-(gain>.02)::int as other_up,sum(cash_now) over w-cash_now as other_cash
             from linked window w as (partition by dt,theme))
             select ts_code,dt,count(*) as themes,max(other_gain/n) as theme_gain,
             max(other_pressure/n) as theme_pressure,max(other_up/n) as diffusion,
             max(other_cash/n) as theme_cash from stats where n>=4 group by 1,2"""
            )
            c.execute(
                f"""copy (with q as (select *,avg(gain) over w as industry,
             avg(pressure) over w as industry_flow,avg((gain>.02)::int) over w as strong,
             avg(cash_now) over(partition by ts_code order by dt rows between 5 preceding and 1 preceding) as usual
             from base window w as (partition by dt,sector))
             select q.*,p.* exclude(ts_code,dt),d.known,{t} as decision,
             q.cash_now/nullif(q.usual,0) as abnormal,q.gain-q.industry as relative,
             (q.remain>avg(q.remain) over(partition by q.dt,q.sector))::int as leading,
             o.pxnext*f.adj_factor/(q.buy_proxy*q.adj_factor)-1-.006 as net
             from q left join peers p using(ts_code,dt) left join dates d using(dt)
             left join morning o on o.ts_code=q.ts_code and o.dt=d.known
             left join refs f on f.ts_code=q.ts_code and f.trade_date=d.known
             where not q.sealed and q.peak<q.up_limit-.005 and q.gain between .0099999 and .0500001
             and q.cash_now>=5000000 order by q.dt,q.ts_code) to '{tmp.as_posix()}' (format parquet,compression zstd)"""
            )
            tmp.replace(path)
            print(
                t,
                c.execute(
                    f"select count(*),count(themes) from '{path.as_posix()}'"
                ).fetchall(),
                flush=True,
            )


BASE = [
    "decision",
    "yesterday",
    "gap",
    "circ_mv",
    "breakout_prev",
    "lag_flow",
    "vr",
    "surge",
    "opening_gain",
    "gain",
    "distance",
    "retreat",
    "spread",
    "cash_now",
    "pressure",
    "recent",
    "burst",
    "turn",
    "illiq",
    "industry",
    "industry_flow",
    "strong",
    "abnormal",
    "relative",
]
THEME = ["themes", "theme_gain", "theme_pressure", "diffusion", "theme_cash"]
TASKS = {
    "persistence": BASE,
    "failure": BASE,
    "launch": BASE + THEME,
    "leading": THEME + ["decision", "relative", "industry", "industry_flow", "strong"],
    "net": BASE + THEME,
}
CUTS = ["20250701", "20251001", "20260101", "20260401", HOLD]


def train_mask(x, cut):
    return (x.dt < cut) & x.known.fillna("99999999").lt(cut)


def train():
    snapshots()
    x = pd.concat(
        [pd.read_parquet(OUT / f"s{t}.parquet") for t in TIMES], ignore_index=True
    )
    assert not x.duplicated(["dt", "ts_code", "decision"]).any()
    assert not x.sealed.any()
    # Theme-conditioned leadership: outperform comparable rising stocks from same industry and finish up from signal.
    x["leading"] = ((x.leading == 1) & (x.remain > 0)).astype(int)
    folds = []
    for cut, end in zip(CUTS, CUTS[1:] + ["99999999"]):
        idx = x.index[(x.dt >= cut) & (x.dt < end)]
        mask = train_mask(x, cut)
        for target, cols in TASKS.items():
            tr = mask & x[target].notna()
            assert x.loc[tr, "known"].max() < cut
            model = (lgb.LGBMRegressor if target == "net" else lgb.LGBMClassifier)(
                num_leaves=9,
                n_estimators=52,
                max_bin=63,
                min_child_samples=350,
                reg_lambda=15,
                learning_rate=0.06,
                n_jobs=4,
                random_state=42,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
            model.fit(x.loc[tr, cols], x.loc[tr, target])
            test = x.loc[idx, cols]
            x.loc[idx, "p_" + target] = (
                model.predict(test)
                if target == "net"
                else model.predict_proba(test)[:, 1]
            )
            folds.append(
                dict(
                    cut=cut,
                    until=end,
                    task=target,
                    last=x.loc[tr, "known"].max(),
                    n=tr.sum(),
                )
            )
            if cut == HOLD:
                model.booster_.save_model(str(OUT / f"{target}.txt"))
        print(cut, len(idx), flush=True)
    z = x[x.dt >= START].copy()
    pd.DataFrame(folds).to_csv(OUT / "folds.csv", index=False)
    z.to_parquet(OUT / "predictions.parquet", index=False)


def rank(z):
    z = z.copy()
    # No ranking across future decision times.
    for key in TASKS:
        z["r_" + key] = z.groupby(["dt", "decision"])["p_" + key].rank(
            pct=True, ascending=key != "failure"
        )
    z["score"] = z[["r_" + k for k in TASKS]].mean(axis=1)
    z["simple"] = (
        z.groupby(["dt", "decision"])[
            ["relative", "distance", "cash_now", "abnormal", "lag_flow"]
        ]
        .rank(pct=True)
        .mean(axis=1)
    )
    return z


def choose(z, mode="multi", lo=0.02, hi=0.04, floor_score=0.70, min_net=0.0):
    q = z[z.gain.between(lo - 1e-10, hi + 1e-10)]
    if mode in TIMES or mode in ("multi", "no_theme"):
        q = q[q.p_net > min_net]
    if mode in TIMES:
        q = q[q.decision == mode]
    if mode == "book":
        q = q[
            q.ts_code.str.endswith(".SZ")
            & (q.circ_mv < 1e6)
            & q.vr.between(1.2, 4.6)
            & (q.pre_close * (1 + q.gain)).between(2, 15)
            & (q.distance > 0)
        ]
    if mode == "simple":
        q = q[q.decision == 35]
    else:
        if mode in TASKS:
            q = q.assign(score=q["r_" + mode])
        if mode == "no_theme":
            q = q.assign(
                score=q[["r_persistence", "r_failure", "r_launch", "r_net"]].mean(
                    axis=1
                )
            )
        q = q[q.score >= floor_score]
    # First qualifying time, then highest score. Never choose the best time in hindsight.
    col = "simple" if mode == "simple" else "score"
    return q.sort_values(
        ["dt", "decision", col, "ts_code"], ascending=[True, True, False, True]
    ).drop_duplicates("dt")


def metrics(z):
    rows = []
    for label, g in [("dev", z[z.dt < HOLD]), ("hold", z[z.dt >= HOLD])]:
        for target in TASKS:
            q = g.dropna(subset=[target])
            if target == "leading":
                q = q[q.themes.notna()]
            y = q[target]
            prob = q["p_" + target]
            rows.append(
                dict(
                    period=label,
                    target=target,
                    n=len(q),
                    mean=y.mean(),
                    auc=roc_auc_score(y, prob) if target != "net" else np.nan,
                    ic=prob.corr(y, method="spearman"),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)


def paths(env, plans):
    early.extend(env, plans)
    keys = pd.concat([q[["ts_code", "dt"]] for q in plans]).drop_duplicates()
    with connect(4) as c:
        c.execute("pragma disable_progress_bar")
        c.read_parquet(str(RAW)).create_view("bars")
        c.register("needed", keys)
        df = c.execute(
            """select * from bars semi join needed using(ts_code,dt)
          where minute_no between 42 and 66"""
        ).fetch_df()
    assert not df.duplicated(["ts_code", "dt", "minute_no"]).any()
    for r in df.itertuples():
        env[2].setdefault((r.ts_code, r.dt), {})[r.minute_no] = r


def breakout(z):
    # Diagnostic only. Include the same warmup as the five core fits.
    cols0 = BASE + THEME + ["ts_code", "dt", "known", "pre_close", "remain"]
    warm = [
        pd.read_parquet(
            OUT / f"s{t}.parquet", columns=cols0, filters=[("dt", "<", START)]
        )
        for t in TIMES
    ]
    universe = pd.concat([*warm, z[cols0]], ignore_index=True)
    with connect(3) as c:
        c.execute("pragma disable_progress_bar")
        c.register(
            "signals",
            universe[["ts_code", "dt", "decision", "pre_close", "gain", "remain"]],
        )
        q = c.execute(
            f"""with hist as (
           select ts_code,trade_date as dt,max(d.high*a.adj_factor) over(partition by ts_code order by trade_date
           rows between 20 preceding and 1 preceding)/a.adj_factor as level
           from {src('daily')} d join {src('adj_factor')} a using(ts_code,trade_date)
           where trade_date between '20241201' and '20261225' and (ts_code like '60%.SH' or ts_code like '00%.SZ'))
           select ts_code,dt,decision,pre_close*(1+gain)/level-1 as excess,
              (pre_close*(1+gain)*(1+remain)<level-.0001)::int as lost
           from signals join hist using(ts_code,dt) where pre_close*(1+gain)>level+.0001"""
        ).fetch_df()
    key = ["ts_code", "dt", "decision"]
    frame = universe.merge(q, on=key, validate="1:1")
    cols = BASE + THEME + ["excess"]
    audits = []
    for cut, end in zip(CUTS, CUTS[1:] + ["99999999"]):
        tr = frame[train_mask(frame, cut)]
        idx = frame.index[(frame.dt >= cut) & (frame.dt < end)]
        model = lgb.LGBMClassifier(
            num_leaves=7,
            n_estimators=50,
            reg_lambda=15,
            min_child_samples=150,
            learning_rate=0.06,
            random_state=42,
            deterministic=True,
            force_col_wise=True,
            n_jobs=3,
            verbosity=-1,
        )
        model.fit(tr[cols], tr.lost)
        frame.loc[idx, "p_lost"] = model.predict_proba(frame.loc[idx, cols])[:, 1]
        audits.append(dict(cut=cut, n=len(tr), last=tr.known.max()))
    pd.DataFrame(audits).to_csv(OUT / "break_folds.csv", index=False)
    model.booster_.save_model(str(OUT / "break.txt"))
    frame[key + ["lost", "p_lost", "excess"]].to_parquet(
        OUT / "breaks.parquet", index=False
    )
    return z.merge(
        frame[key + ["p_lost", "excess"]], on=key, how="left", validate="1:1"
    )


def review():
    z = rank(pd.read_parquet(OUT / "predictions.parquet"))
    metrics(z)
    z = breakout(z)
    env, base, b, close = pf.prepare()
    o = early.Combined(
        b.roles, b.breadth, pf.rotation(close, env[0], stop=60), True, True, True
    )
    plans = {
        str(k): choose(z, k)
        for k in [*TIMES, "multi", "simple", "book", "no_theme", *TASKS]
    }
    plans["guard"] = choose(z[~(z.p_lost >= 0.5)])
    plans["break"] = choose(z[z.p_lost < 0.5], "launch")
    plans["baseline"] = z.head(0)
    for name in ("pre", "heat"):
        plans[name] = pd.read_csv(
            early.OUT / f"{name}_signals.csv", dtype={"dt": str}
        ).assign(decision=35)
    grid = {
        (l, h, f, m): choose(z, "multi", l, h, f, m)
        for l in (0.015, 0.02, 0.025)
        for h in (0.035, 0.04, 0.045)
        for f in (0.65, 0.70, 0.75)
        for m in (-0.002, 0.0, 0.002)
    }
    paths(env, [*plans.values(), *grid.values()])
    rows = []

    def test(plan, **kw):
        return early.evaluate(env, base, o, plan, folder=OUT, **kw)

    for name, q in plans.items():
        q.to_csv(OUT / f"{name}_signals.csv", index=False)
        r = test(q, save=name)
        t = pd.read_csv(OUT / f"{name}_orders.csv", dtype={"day": str, "entry": str})
        buys = t[t.early & t.status.isin(["buy", "partial_buy"])]
        sold = t[t.early & t.status.eq("sell")][["entry", "code"]]
        pnl = (
            t[t.early & t.side.eq("sell")]
            .groupby(["entry", "code"])
            .pnl.sum()
            .reset_index()
        )
        settled = sold.merge(pnl, on=["entry", "code"], validate="1:1")
        hits = buys.merge(
            z[["dt", "ts_code", "decision", "launch", "failure"]].assign(
                first=lambda a: a.decision + 1
            ),
            left_on=["day", "code", "first"],
            right_on=["dt", "ts_code", "first"],
            how="left",
            validate="1:1",
        )
        assert len(hits) == r["fills"] and not r["over"]
        late = settled[settled.entry >= HOLD]
        rows.append(
            dict(
                plan=name,
                **r,
                closed=len(settled),
                closed_win=settled.pnl.gt(0).mean(),
                seal=hits.launch.mean(),
                bad=hits.failure.mean(),
                hold_closed=len(late),
                hold_win=late.pnl.gt(0).mean(),
                hold_pnl=late.pnl.sum(),
            )
        )
    df = pd.DataFrame(rows).set_index("plan")
    df.to_csv(OUT / "summary.csv")
    print(
        df[
            [
                "ret",
                "dd",
                "h3",
                "fills",
                "closed_win",
                "seal",
                "early_pnl",
                "hold_closed",
                "hold_pnl",
            ]
        ]
        .round(4)
        .to_string(),
        flush=True,
    )
    for k, path in [
        ("baseline", pf.OUT / "ma60_nav.csv"),
        ("pre", early.OUT / "pre_nav.csv"),
        ("heat", early.OUT / "heat_nav.csv"),
    ]:
        assert np.allclose(
            pd.read_csv(OUT / f"{k}_nav.csv").equity,
            pd.read_csv(path).equity,
            rtol=0,
            atol=0.005,
        )
    trials = [
        dict(lo=l, hi=h, threshold=f, edge=m, **test(q, lo=l, hi=h))
        for (l, h, f, m), q in grid.items()
    ]
    grid_df = pd.DataFrame(trials)
    grid_df.to_csv(OUT / "robust.csv", index=False)
    stress = []
    for k in ("baseline", "multi", "heat", "pre"):
        for scenario, pol, cap in [
            ("base", Policy(), 50000),
            ("delay", Policy(delay=1), 50000),
            ("thin", Policy(participation=0.001), 50000),
            ("adverse", Policy(adverse=True), 50000),
            ("slip", Policy(slippage=0.003), 50000),
            ("20k", Policy(), 20000),
            ("100k", Policy(), 100000),
        ]:
            stress.append(
                dict(plan=k, scenario=scenario, **test(plans[k], pol=pol, capital=cap))
            )
    pd.DataFrame(stress).to_csv(OUT / "stress.csv", index=False)
    independent = early.evaluate(
        env, {}, replace(o, targets={}), plans["multi"], folder=OUT, save="only"
    )
    pd.DataFrame([independent]).to_csv(OUT / "standalone.csv", index=False)


NAMES = {
    "baseline": "上一版股票与 ETF",
    "pre": "原盘前筛选",
    "heat": "原热点筛选",
    "35": "固定 09:35",
    "45": "固定 09:45",
    "60": "固定 10:00",
    "simple": "个股强度",
    "book": "同花顺条件改编",
    "multi": "五模型择时",
    "no_theme": "去掉联动分数",
    "persistence": "持续压力优先",
    "failure": "低回落风险优先",
    "launch": "首板概率优先",
    "leading": "题材联动优先",
    "net": "收益分优先",
    "guard": "择时加突破风险过滤",
    "break": "突破确认后选首板",
}


def report():
    df = pd.read_csv(OUT / "summary.csv", index_col="plan")
    g = pd.read_csv(OUT / "robust.csv")
    stress = pd.read_csv(OUT / "stress.csv")
    hold = pd.read_csv(OUT / "metrics.csv").query("period=='hold'")
    b = pd.read_parquet(OUT / "breaks.parquet")
    b = b[b.dt >= HOLD]
    auc = roc_auc_score(b.lost, b.p_lost)
    base = df.loc["baseline"]
    r = df.loc["multi"]
    only = pd.read_csv(OUT / "standalone.csv").iloc[0]
    lines = [
        "# 提前买入与首板预测复盘",
        "",
        "2025-07-01 至 2026-12-25，共用 5 万元账户，收益扣除模拟成本，未年化。原股票与 ETF 组合的逐日权益已核对。",
        "",
        f"五模型叠加后累计 {r.ret:+.2%}，原组合 {base.ret:+.2%}。新增信号独立开户为 {only.ret:+.2%}。当前结果不支持替换原组合。",
        "",
        f"新增 {r.fills:.0f} 笔成交中 {r.inside:.0f} 笔实际成交在 2% 至 4% 区间，{r.over:.0f} 笔超过上限。2026 下半年入场且已平仓 {r.hold_closed:.0f} 笔，胜率 {r.hold_win:.2%}，合计 {r.hold_pnl:+,.2f} 元。样本很小。",
        "",
        "## 策略对照",
        "",
        "成交、胜率、封板率、损益只计新增订单，组合指标包括原股票与 ETF。胜率只计完整平仓，损益含期末持仓估值。",
        "",
        "|方案|成交|胜率|封板率|损益（元）|组合收益|最大回撤|2026 下半年|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in NAMES.items():
        q = df.loc[key]
        trade = (
            f"{q.fills:.0f}|{q.closed_win:.2%}|{q.seal:.2%}|{q.early_pnl:+,.2f}"
            if q.fills
            else "—|—|—|—"
        )
        lines.append(f"|{name}|{trade}|{q.ret:+.2%}|{q.dd:.2%}|{q.h3:+.2%}|")
    lines += [
        "",
        "## 冻结模型后的预测表现",
        "",
        "2026-07-01 起停止重训。该时段此前用于项目复盘，属于本轮时间留出。以下样本含同一股票在多个时刻的观测，不能视为独立交易。分类 AUC 衡量排序，0.5 为随机水平。收益回归使用秩相关。",
        "",
    ]
    for row in hold.itertuples():
        stat = f"AUC {row.auc:.3f}" if row.target != "net" else f"秩相关 {row.ic:.4f}"
        lines.append(f"- {NAMES[row.target]}，{row.n:,} 条，{stat}")
    lines += [
        f"- 另测突破前 20 个交易日高点后收盘失守，{len(b):,} 条，AUC {auc:.3f}。该项是在查看五模型表现后增加的诊断。",
        "",
        "## 单笔结果拆分",
        "",
        "|方案|盈利笔数|平均盈利（元）|亏损笔数|平均亏损（元）|",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ["heat", "launch", "multi"]:
        t = pd.read_csv(OUT / f"{name}_orders.csv")
        t = t[t.early & t.side.eq("sell")]
        closed = t[t.status == "sell"].set_index(["entry", "code"]).index
        pnl = t.groupby(["entry", "code"]).pnl.sum().reindex(closed)
        pos = pnl[pnl > 0]
        neg = pnl[pnl < 0]
        lines.append(
            f"|{NAMES[name]}|{len(pos)}|{pos.mean():.2f}|{len(neg)}|{neg.mean():.2f}|"
        )
    lines += [
        "",
        "## 鲁棒性",
        "",
        f"81 组参数的组合收益从 {g.ret.min():.2%} 到 {g.ret.max():.2%}，中位数 {g.ret.median():.2%}。{(g.ret>base.ret).sum()} 组跑赢基线，{(g.early_pnl>0).sum()} 组新增损益为正。参数组合共享样本，不代表独立试验。",
        "",
        "固定 2% 至 4%，仅调整综合分与收益预测门槛。",
        "",
        "|综合分|预测门槛|成交|新增损益（元）|组合收益|",
        "|---|---:|---:|---:|---:|",
    ]
    for v in g[(g.lo == 0.02) & (g.hi == 0.04)].itertuples():
        lines.append(
            f"|{v.threshold:.2f}|{v.edge:+.1%}|{v.fills}|{v.early_pnl:+,.2f}|{v.ret:+.2%}|"
        )
    lines += [
        "",
        "## 成交压力",
        "",
        "|情景|原组合|原热点|五模型|五模型新增净损益（元）|",
        "|---|---:|---:|---:|---:|",
    ]
    for key, s in stress.groupby("scenario", sort=False):
        q = s.set_index("plan")
        label = dict(
            base="基准",
            slip="滑点 0.3%",
            delay="晚一分钟",
            thin="参与率 0.1%",
            adverse="分钟高买低卖",
        ).get(key, key + " 本金")
        lines.append(
            f"|{label}|{q.loc['baseline','ret']:+.2%}|{q.loc['heat','ret']:+.2%}|{q.loc['multi','ret']:+.2%}|{q.loc['multi','early_pnl']:+,.2f}|"
        )
    lines += [
        "",
        "资金方向使用分钟收盘位置加权成交额估算。题材使用前一交易日有记录的概念成分。未接入动态竞价。口径、限制和复现步骤见 docs/timed-models.md。",
    ]
    (OUT / "提前买入复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()
    review()
    report()
