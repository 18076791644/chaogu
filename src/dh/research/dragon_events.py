"""Main board event recall, frozen yearly predictions and cash-only execution."""

import numpy as np
import pandas as pd
import lightgbm as lgb
from dh.data.duck import DERIVED_DIR, connect, src
from dh.research import active_rotation as v8, early_flow
from dh.sim.minute_fills import Policy, match

OUT = DERIVED_DIR / "dragons_v10"
BASE = "pct_chg amp location change5 change20 recent turnover_rate volume_ratio circ_mv pb winner width flow avgflow big margin auction_count breadth".split()
OPEN = ["gap", "auction_share"]
BOARD = "open_times first_time last_time pressure peers inst seats net_rate".split()


def events(c):
    c.execute(
        f"""create temp table sessions as select trade_date,dense_rank() over(order by trade_date) i
    from (select distinct trade_date from {src('daily')} where trade_date between '20191001' and '20261225')"""
    )
    c.execute(
        f"""create temp table u as select ts_code,trade_date,i,name,industry,limit_times,open_times,
       try_cast(first_time as int) first_time,try_cast(last_time as int) last_time,
       fd_amount/nullif(float_mv,0) pressure,count(*) over(partition by trade_date,industry) peers
       from {src('limit_list_d')} a join sessions using(trade_date)
       anti join {src('stock_st')} s using(ts_code,trade_date)
       where a."limit"='U' and (ts_code like '60%.SH' or ts_code like '00%.SZ')"""
    )
    c.execute(
        """create temp table starts as with seq as (
       select *,lead(i,1) over w i2,lead(i,2) over w i3,lead(i,3) over w i4,
       lead(limit_times,1) over w h2,lead(limit_times,2) over w h3,lead(limit_times,3) over w h4
       from u window w as (partition by ts_code order by i))
       select ts_code,trade_date,i,name,industry,open_times,first_time,last_time,pressure,peers,
       coalesce(i2=i+1 and h2=2,false)::int second_board,
       coalesce(i2=i+1 and h2=2 and i3=i+2 and h3=3 and i4=i+3 and h4=4,false)::int dragon
       from seq where limit_times=1 and trade_date>='20200101' and i<=(select max(i)-3 from sessions)"""
    )


def build():
    OUT.mkdir(exist_ok=True)
    with connect(5) as c:
        c.execute(
            "set memory_limit='6GB';set preserve_insertion_order=false;pragma disable_progress_bar"
        )
        events(c)
        c.execute(
            f"""create temp table d as select d.ts_code,d.trade_date,i,d.pct_chg,
        (d.high-d.low)/d.pre_close amp,(d.close-d.low)/nullif(d.high-d.low,0) as location,
        d.close*a.adj_factor px,d.amount,avg((pct_chg>0)::int) over(partition by i) breadth
        from {src('daily')} d join sessions using(trade_date)
        left join {src('adj_factor')} a using(ts_code,trade_date)
        where (d.ts_code like '60%.SH' or d.ts_code like '00%.SZ') and d.pre_close>0"""
        )
        c.execute(
            f"""create temp table hist as select d.*,b.turnover_rate,b.volume_ratio,b.circ_mv,b.pb,
        y.winner_rate winner,(y.cost_85pct-y.cost_15pct)/nullif(y.cost_50pct,0) width,
        f.net_mf_amount/nullif(d.amount,0) flow,
        (f.buy_elg_amount+f.buy_lg_amount-f.sell_elg_amount-f.sell_lg_amount)/nullif(d.amount,0) big,
        (m.rzmre-m.rzche)/nullif(m.rzye,0) margin
        from d left join {src("daily_basic")} b using(ts_code,trade_date)
        left join {src("cyq_perf")} y using(ts_code,trade_date)
        left join {src("moneyflow")} f using(ts_code,trade_date)
        left join {src("margin_detail")} m using(ts_code,trade_date)"""
        )
        c.execute(
            """create temp table h as select *,px/lag(px,5) over w-1 change5,
        px/lag(px,20) over w-1 change20,avg(flow) over w5 avgflow,
        countif(pct_chg>=9.8) over w20 recent,avg(amount) over w5 turnover5
        from hist window w as (partition by ts_code order by i),
        w5 as (w rows between 4 preceding and current row),w20 as (w rows between 19 preceding and current row)"""
        )
        c.execute(
            f"""create temp table a as select ts_code,trade_date,i,
        o.open/nullif(l.pre_close,0)-1 gap,o.amount as auction_amount
        from {src('stk_auction_o')} o join sessions using(trade_date)
        join {src('stk_limit')} l using(ts_code,trade_date)
        where ts_code like '60%.SH' or ts_code like '00%.SZ'"""
        )
        cols = ",".join(
            "h." + k + "::float as " + k for k in BASE if k != "auction_count"
        )
        c.execute(
            f"""copy (select h.ts_code,h.trade_date as prev,t.trade_date dt,t.i::int i,{cols},
          (a0.auction_amount/nullif(h.amount*1000,0))::float auction_count,
          a.gap::float gap,(a.auction_amount/nullif(h.turnover5*1000,0))::float auction_share,
          (s.i is not null)::tinyint first_board,coalesce(s.dragon,0)::tinyint dragon
          from h join sessions t on t.i=h.i+1
          left join a a0 on a0.ts_code=h.ts_code and a0.i=h.i
          left join a on a.ts_code=h.ts_code and a.i=t.i
          left join starts s on s.ts_code=h.ts_code and s.i=t.i
          anti join {src('stock_st')} st on st.ts_code=h.ts_code and st.trade_date=h.trade_date
          anti join u on u.ts_code=h.ts_code and u.i=h.i
          where t.trade_date>='20200101' and t.i<=(select max(i)-3 from sessions)
          order by t.i,h.ts_code) to '{(OUT/"before.parquet").as_posix()}' (format parquet,compression zstd)"""
        )
        c.execute(
            f"""copy (select s.*, {cols},a.auction_amount/nullif(h.amount*1000,0) auction_count,
          a.gap,a.auction_amount/nullif(p.turnover5*1000,0) auction_share,
          l.net_rate,b.inst,m.seats,t.trade_date as next_day
          from starts s join sessions t on t.i=s.i+1
          left join h on h.ts_code=s.ts_code and h.i=s.i
          left join h p on p.ts_code=s.ts_code and p.i=s.i-1
          left join a on a.ts_code=s.ts_code and a.i=s.i
          left join (select trade_date,ts_code,median(net_rate) net_rate from {src('top_list')} group by 1,2) l on l.trade_date=s.trade_date and l.ts_code=s.ts_code
          left join (select trade_date,ts_code,median(net_buy) inst from {src('top_inst')} where exalter like '%机构专用%' group by 1,2) b on b.trade_date=s.trade_date and b.ts_code=s.ts_code
          left join (select trade_date,ts_code,median(net_amount) seats from {src('hm_detail')} group by 1,2) m on m.trade_date=s.trade_date and m.ts_code=s.ts_code
          order by s.i,s.ts_code) to '{(OUT/"starts.parquet").as_posix()}' (format parquet)"""
        )


def fit_rank(x, cols, label, year, thin=False):
    test = x.year.eq(year)
    cutoff = x.loc[test, "i"].min() - 5
    train = x.i.lt(cutoff)
    if thin:
        # Keep all positives and a reproducible random 1/12 of negatives.
        train &= x[label].eq(1) | (np.random.default_rng(17).random(len(x)) < 1 / 12)
    model = lgb.LGBMClassifier(
        n_estimators=75,
        num_leaves=15,
        min_child_samples=80,
        learning_rate=0.06,
        random_state=17,
        verbosity=-1,
        n_jobs=5,
        deterministic=True,
        force_col_wise=True,
    )
    model.fit(x.loc[train, cols], x.loc[train, label])
    scores = model.predict_proba(x.loc[test, cols])[:, 1]
    return scores, dict(
        year=year,
        n=int(train.sum()),
        positive=int(x.loc[train, label].sum()),
        last=x.loc[train, "dt"].max(),
        start=x.loc[test, "dt"].min(),
    )


def rank_day(x, key):
    return x.groupby("dt")[key].rank(ascending=False, method="first").astype(int)


def predict():
    start = pd.read_parquet(OUT / "starts.parquet").rename(columns={"trade_date": "dt"})
    assert not start.duplicated(["ts_code", "dt"]).any()
    before = pd.read_parquet(OUT / "before.parquet")
    assert (before.prev < before.dt).all() and not before.duplicated(
        ["ts_code", "dt"]
    ).any()
    records = []
    for x, kind, models in [
        (
            before,
            "before",
            [("prior", BASE, "first_board"), ("opening", BASE + OPEN, "first_board")],
        ),
        (
            start,
            "post",
            [
                ("four", BASE + OPEN + BOARD, "dragon"),
                ("two", BASE + OPEN + BOARD, "second_board"),
            ],
        ),
    ]:
        x["year"] = x.dt.str[:4].astype(int)
        parts = []
        for year in range(2023, 2027):
            part = x.loc[
                x.year == year,
                ["ts_code", "dt", "dragon", "gap"]
                + (["next_day", "second_board"] if kind == "post" else ["first_board"]),
            ].copy()
            for k, cols, label in models:
                part[k], audit = fit_rank(x, cols, label, year, kind == "before")
                records.append(dict(model=k, **audit))
                part[k + "_rank"] = rank_day(part, k)
            parts.append(part)
            print(kind, year, len(part), flush=True)
        pd.concat(parts).to_parquet(OUT / (kind + "_scores.parquet"), index=False)
    pd.DataFrame(records).to_csv(OUT / "training.csv", index=False)


def evaluate():
    post = pd.read_parquet(OUT / "post_scores.parquet")
    pre = pd.read_parquet(OUT / "before_scores.parquet")
    winners = post[post.dragon == 1].merge(
        pre[["ts_code", "dt", "prior_rank", "opening_rank"]],
        on=["ts_code", "dt"],
        how="left",
        validate="1:1",
    )
    winners["combined"] = winners[["opening_rank", "four_rank"]].min(axis=1)
    winners.to_csv(OUT / "dragon_ranks.csv", index=False)
    stats = []
    for yr in ["all", "2023", "2024", "2025", "2026"]:
        w = winners if yr == "all" else winners[winners.dt.str.startswith(yr)]
        for k in ["prior", "opening", "four", "two", "combined"]:
            ranks = w["combined" if k == "combined" else k + "_rank"]
            for size in [1, 5, 10, 20, 25, 30, 35, 40, 50, 100]:
                stats.append(
                    dict(
                        year=yr,
                        model=k,
                        size=size,
                        total=len(w),
                        hits=ranks.le(size).sum(),
                        recall=ranks.le(size).mean(),
                    )
                )
    pd.DataFrame(stats).to_csv(OUT / "recall.csv", index=False)
    env, base, overlay, _ = v8.pf.prepare()
    days = env[0]

    def short(x, key, after):
        q = x[x[key + "_rank"] <= 30].copy()
        if after:
            q["dt"] = q.next_day
        q = q[q.dt.isin(days)]
        return (
            q[["ts_code", "dt", "dragon", key + "_rank"]]
            .rename(columns={key + "_rank": "position"})
            .assign(stage=key)
        )

    picks = pd.concat(
        [short(pre, "opening", False), short(post, "four", True)], ignore_index=True
    )
    with connect(4) as c:
        c.register("picks", picks)
        c.read_parquet(str(early_flow.RAW)).create_view("bars")
        obs = c.execute(
            f"""select p.*,m.close as price,l.up_limit,m.close/l.pre_close-1 gain
          from picks p left join bars m on m.day=p.dt and m.ts_code=p.ts_code and m.minute_no=35
          left join {src('stk_limit')} l on l.trade_date=p.dt and l.ts_code=p.ts_code
          order by dt,position"""
        ).fetch_df()
        assert len(obs) == len(picks)
        bars = c.execute(
            """select b.* from bars b semi join picks p on p.dt=b.day and p.ts_code=b.ts_code
          where minute_no between 36 and 40"""
        ).fetch_df()
    paths = {}
    for b in bars.itertuples():
        paths.setdefault((b.day, b.ts_code), {})[b.minute_no] = b

    def status(r):
        if not np.isfinite(r.price + r.up_limit) or r.price <= 0:
            return "missing"
        if round(r.price * 100) >= round(r.up_limit * 100):
            return "sealed"
        cap = min(round(r.up_limit * 100) - 1, int(r.price * 101 + 1e-7))
        if cap > 9900:
            return "budget"
        n, _, _ = match(paths.get((r.dt, r.ts_code), {}), 36, 100, cap, True, Policy())
        return "filled" if n == 100 else "unfilled"

    obs["status"] = [status(r) for r in obs.itertuples()]
    obs.to_csv(OUT / "watch_audit.csv", index=False)
    plans = {}
    for stage, q in obs.groupby("stage"):
        # No fill status or future outcome in selection.
        for key, mask in [
            ("open", q.gain.between(0, 0.095)),
            ("early", q.gain.between(0.02, 0.04)),
        ]:
            plans[stage + "_" + key] = (
                q[mask & (q.price < q.up_limit) & (q.price <= 98)]
                .sort_values(["dt", "position"])
                .drop_duplicates("dt")[["dt", "ts_code"]]
            )
    live = pd.read_parquet(OUT / "morning.parquet")
    gate = v8.regimes()
    live = live[live.px <= 98].sort_values(
        ["dt", "expected", "ts_code"], ascending=[True, False, True]
    )
    for threshold in [0.005, 0.01, 0.015]:
        eligible = live[live.expected >= threshold]
        for mode, q in [("all", eligible), ("trend", v8.gate(eligible, gate))]:
            plans[f"return_{mode}_{threshold}"] = q.drop_duplicates("dt")[
                ["dt", "ts_code"]
            ]
    original = v8.gate(v8.select(v8.features(), "surge"), gate)
    plans["stock_v8"] = original[["dt", "ts_code"]]
    for group in ["all", "trend"]:
        extra = plans["return_" + group + "_0.005"]
        plans["stock_plus_" + group] = pd.concat(
            [plans["stock_v8"], extra]
        ).drop_duplicates("dt")
    # Cover every possible pending sale to the final session.
    windows = pd.DataFrame(
        [
            (code, days[j])
            for code, d in pd.concat(plans.values()).groupby("ts_code").dt.min().items()
            for j in range(days.index(d), len(days), 45)
        ],
        columns=["ts_code", "dt"],
    )
    early_flow.extend(env, [windows])
    o = v8.Allocation({}, {}, {}, budget=0.2, moving=v8.stops())
    stock = v8.Allocation(
        overlay.roles,
        overlay.breadth,
        {},
        True,
        True,
        True,
        budget=0.20,
        moving=o.moving,
    )
    rows = []
    for key, plan in plans.items():
        for label, policy in [
            ("normal", Policy()),
            ("stress", Policy(delay=1, participation=0.001, slippage=0.003)),
        ]:
            shared = key.startswith("stock_")
            result, _ = v8.simulate(
                env,
                base if shared else {},
                stock if shared else o,
                plan,
                policy=policy,
                save=key + "_" + label,
                output_dir=OUT,
                cache_horizon=len(days),
            )
            rows.append(dict(model=key, scenario=label, **result))
    z = pd.DataFrame(rows)
    z.to_csv(OUT / "accounts.csv", index=False)
    report(z, obs, post, pre, pd.DataFrame(stats))
    return z


def morning(c):
    # Labels used only for training and never for row eligibility.
    c.read_parquet(str(early_flow.RAW)).create_view("morning10")
    c.read_parquet(str(OUT / "before_scores.parquet")).create_view("ranks10")
    c.read_parquet(str(OUT / "before.parquet")).create_view("base10")
    events(c)
    return c.execute(
        f"""with bars as (
     select day,ts_code,max(high) hi,min(low) lo,sum(amount) cash,
       max(close) filter(minute_no=35) px,max(open) filter(minute_no=31) op,
       sum(amount) filter(minute_no>=34)/sum(amount) late
     from morning10 where minute_no between 31 and 35 group by 1,2 having count(*)=5 and sum(amount)>0),
    chosen as (select b.day dt,b.ts_code,b.cash,b.late,b.px,b.px/l.pre_close-1 gain,
       (b.px-b.lo)/nullif(b.hi-b.lo,0) strength,b.px/b.op-1 bounce,
       (b.hi-b.lo)/l.pre_close as swing
       from bars b join {src("stk_limit")} l on l.ts_code=b.ts_code and l.trade_date=b.day
       where b.px/l.pre_close between 1.02 and 1.04 and b.px<l.up_limit and b.cash>=5000000),
    prices as (select m.ts_code,m.day,m.minute_no,m.close*a.adj_factor px
       from morning10 m join {src("adj_factor")} a on a.trade_date=m.day and a.ts_code=m.ts_code
       where m.minute_no in (31,36))
    select f.*,r.opening_rank,r.prior_rank,x.cash,x.late,x.px,x.gain,x.strength,x.bounce,x.swing,
       t.trade_date as label_day,b.px/nullif(a.px,0)-1 as y
    from chosen x join base10 f using(dt,ts_code) join ranks10 r using(dt,ts_code)
    left join sessions t on t.i=f.i+1
    left join prices a on a.day=x.dt and a.ts_code=x.ts_code and a.minute_no=36
    left join prices b on b.day=t.trade_date and b.ts_code=x.ts_code and b.minute_no=31
    order by f.dt,f.ts_code"""
    ).fetch_df()


def rolling():
    with connect(4) as c:
        x = morning(c)
    fields = (
        BASE
        + OPEN
        + "opening_rank prior_rank cash late gain strength bounce swing".split()
    )
    x["expected"] = np.nan
    records = []
    for month, g in x[x.dt >= "20250701"].groupby(x.dt.str[:6]):
        train = x[(x.i < g.i.min() - 6) & x.y.notna()]
        assert train.label_day.max() < g.dt.min()
        model = lgb.LGBMRegressor(
            n_estimators=60,
            num_leaves=9,
            min_child_samples=100,
            learning_rate=0.05,
            random_state=17,
            n_jobs=4,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(train[fields], train.y.clip(-0.1, 0.1))
        x.loc[g.index, "expected"] = model.predict(g[fields])
        records.append(
            dict(
                month=month,
                n=len(train),
                last_label=train.label_day.max(),
                start=g.dt.min(),
            )
        )
    pd.DataFrame(records).to_csv(OUT / "morning_training.csv", index=False)
    live = x[x.expected.notna()].drop(
        columns=["y", "label_day", "dragon", "first_board"]
    )
    live.to_parquet(OUT / "morning.parquet", index=False)
    print(len(live), live.expected.describe())


def report(z, obs, post, pre, stats):
    starts = pd.read_parquet(OUT / "starts.parquet")
    starts[starts.dragon.eq(1)].to_csv(OUT / "events.csv", index=False)
    lines = [
        "# 猎龙台 V10 主板四连板研究",
        "",
        f"2020 年起有完整观察窗口的首板 {len(starts):,} 次，其中 {starts.dragon.sum():,} 次连续四个交易日封板。2020–2022 年用于初始训练，2023 年起逐年外推。评估分母 {post.dragon.sum():,} 次，首板前缺少合格记录的 {post.dragon.sum()-pre.dragon.sum():,} 次仍计为漏选。日期按首板日。",
        "",
        "|每日每轮上限|前收盘|首板日开盘|首板收盘|两轮并集|",
        "|---|---:|---:|---:|---:|",
    ]
    for size, g in stats[stats.year == "all"].groupby("size"):
        r = g.set_index("model").recall
        lines.append(
            f"|{size}|{r.prior:.2%}|{r.opening:.2%}|{r.four:.2%}|{r.combined:.2%}|"
        )
    lines += [
        "",
        "并集为开盘与首板收盘，额度分别计算。首板收盘信号最早次日尝试。",
        "",
        "## 观察名单与模拟成交",
        "",
        "|时点|名单总记录|命中四板|已封|可模拟买一手|未成交|价格或预算不满足|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stage, g in obs.groupby("stage"):
        w = g[g.dragon == 1]
        a = w.status.value_counts()
        lines.append(
            f"|{stage}|{len(g)}|{len(w)}|{a.get('sealed',0)}|{a.get('filled',0)}|{a.get('unfilled',0)}|{a.get('missing',0)+a.get('budget',0)}|"
        )
    lines += [
        "",
        "每轮前 30 名，按 09:35 观察、09:36 起五分钟模拟一手，限价不超观察价上浮 1% 且低于涨停一分钱，限额 9900 元。此处逐票独立测算，未要求账户有可用仓位。",
        "",
        "## 纯股票连续账户",
        "",
        "2025-07-01 至 2026-12-25，初始 5 万元，末三日首板标签未成熟，不发新模型信号。保留持仓市值，缺行情沿用上次估值。压力测试同时延迟一分钟、滑点 0.3%、成交参与率 0.1%。",
        "",
        "|方案|场景|收益|回撤|平仓|胜率|26下|缺价持仓日合计|期末持仓数|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in z.itertuples():
        win = f"{r.win:.2%}" if r.n else "—"
        lines.append(
            f"|{r.model}|{r.scenario}|{r.ret:.2%}|{r.dd:.2%}|{r.n}|{win}|{r.h3:.2%}|{r.stale}|{r.open_end}|"
        )
    lines += [
        "",
        "opening 是首板日开盘预测池，four 为前收盘首板池。open 筛早盘涨幅 0–9.5%，early 筛 2–4%。return 在全市场 2–4% 候选内按月重训次日毛收益排序，数字为预测门槛，trend 叠加前日上证趋势。stock_plus 只在 V8 趋势策略无信号日补充机会。全组保留原风险否决。收益模型训练目标与最长五日持有规则不同。零成交无法验证策略。",
    ]
    (OUT / "四连板复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def run():
    build()
    predict()
    rolling()
    evaluate()


if __name__ == "__main__":
    run()
