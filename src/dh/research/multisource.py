"""Point-in-time cross-sectional research on frozen V8 candidates."""

from dataclasses import replace, dataclass
import numpy as np
import pandas as pd
from dh.data.duck import connect, src, DERIVED_DIR
from dh.research import active_rotation as v8
from dh.sim.minute_fills import Policy

OUT = DERIVED_DIR / "multi_v9"
SOURCES = {
    "moneyflow": "avg(net_mf_amount) flow",
    "moneyflow_dc": "avg(net_amount_rate) dc",
    "moneyflow_ths": "avg(net_amount) ths,avg(net_d5_amount) persistent",
    "cyq_perf": "avg(winner_rate) winner,avg((cost_15pct-cost_85pct)/nullif(cost_50pct,0)) compact",
    "margin_detail": "avg((rzmre-rzche)/nullif(rzye,0)) financing",
    "hm_detail": "median(net_amount) seats",
    "top_inst": "median(net_buy) filter(where exalter like '%机构专用%') inst",
    "top_list": "median(net_rate) board",
    "ths_hot": "min(rank)*-1 thot",
    "dc_hot": "min(rank)*-1 dhot",
    "anns_d": "max(regexp_matches(title,'立案调查|退市风险|违规担保|减持计划|业绩预亏')::int) warning",
}
GROUPS = dict(
    flow=["flow", "dc", "ths", "persistent"],
    chips=["winner", "compact"],
    capital=["financing", "seats", "inst", "board"],
    attention=["thot", "dhot"],
    industry=["sector_dc", "sector_ths", "theme"],
)


def panel(c, x):
    keys = x[["prev", "ts_code"]].rename(columns={"prev": "trade_date"})
    c.register("wanted_v9", keys)
    span = "(select min(trade_date) from wanted_v9) and (select max(trade_date) from wanted_v9)"
    c.execute("create or replace temp table f as select * from wanted_v9")
    for n, fields in SOURCES.items():
        d = "ann_date" if n == "anns_d" else "trade_date"
        safe = ""
        if n.endswith("_hot"):
            safe = "and replace(left(rank_time,10),'-','')=trade_date"
        if n == "anns_d":
            safe = "and replace(left(rec_time,10),'-','')<=ann_date"
        c.execute(
            f"""create or replace temp table f as select * from f left join
          (select {d} as trade_date,ts_code,{fields} from {src(n)}
           where {d} between {span} {safe} group by 1,2) using(trade_date,ts_code)"""
        )
    for provider, field in [("dc", "net_amount_rate"), ("ths", "net_amount")]:
        c.execute(
            f"""create or replace temp table f as select * from f left join
        (select trade_date,con_code as ts_code,median({field}) sector_{provider}
        from {src(provider+'_member')} m join {src('moneyflow_ind_'+provider)} i using(trade_date,ts_code)
        where trade_date between {span} group by 1,2) using(trade_date,ts_code)"""
        )
    c.execute(
        f"""create or replace temp table themes9 as with g as
        (select k.trade_date,k.ts_code,k.con_code,d.pct_chg from {src("kpl_concept_cons")} k
          join {src("daily")} d on d.ts_code=k.con_code and d.trade_date=k.trade_date
          where k.trade_date between {span}),
        t as (select trade_date,con_code,avg(pct_chg) over(partition by trade_date,ts_code) strength from g)
        select trade_date,con_code as ts_code,median(strength) theme from t group by 1,2"""
    )
    z = c.execute(
        "select * from f left join themes9 using(trade_date,ts_code)"
    ).fetch_df()
    return x.merge(
        z.rename(columns={"trade_date": "prev"}), on=["prev", "ts_code"], validate="1:1"
    )


def mood(c):
    r = (
        c.execute(
            f"""with a as (select trade_date,avg((pct_chg>0)::int) breadth from {src('daily')}
       where trade_date>='20250101' and (ts_code like '60%.SH' or ts_code like '00%.SZ') group by 1),
    b as (select trade_date,avg(("limit"='U')::int) seal from {src('limit_list_d')}
       where trade_date>='20250101' and "limit" in ('U','Z') group by 1)
    select trade_date,breadth,seal,net_amount_rate market_flow from a left join b using(trade_date)
     left join {src('moneyflow_mkt_dc')} using(trade_date) order by 1"""
        )
        .fetch_df()
        .set_index("trade_date")
    )
    r["mood"] = r.rolling(60, min_periods=40).rank(pct=True).mean(axis=1, skipna=False)
    return r


def scores(x):
    if not (x.prev < x.dt).all():
        raise ValueError("future signal")
    for group, columns in GROUPS.items():
        ranks = x.groupby("dt")[columns].rank(pct=True)
        x[group + "_score"] = ranks.fillna(0.5).mean(axis=1)
    return x


FACTORS = [k + "_score" for k in GROUPS]


def labels(c, x, days):
    # Separate next-session adjusted return proxy for learning only.
    keys = x[["dt", "ts_code"]].copy()
    keys["end"] = keys.dt.map(dict(zip(days, days[1:])))
    c.register("learn9", keys)
    c.read_parquet(str(v8.early_flow.RAW)).create_view("bars9")
    return c.execute(
        f"""with prices as
       (select day,m.ts_code,minute_no,close*adj_factor px from bars9 m join {src("adj_factor")} a
        on a.trade_date=m.day and a.ts_code=m.ts_code where minute_no in (31,36))
       select k.dt,k.ts_code,k."end",b.px/nullif(a.px,0)-1 as y from learn9 k
       left join prices a on a.day=k.dt and a.ts_code=k.ts_code and a.minute_no=36
       left join prices b on b.day=k."end" and b.ts_code=k.ts_code and b.minute_no=31"""
    ).fetch_df()


def expanding(x, days):
    weights = []
    result = pd.Series(index=x.index, dtype=float)
    quarters = pd.to_datetime(x.dt).dt.to_period("Q")
    for q, g in x.groupby(quarters):
        start = g.dt.min()
        cutoff = days[max(0, days.index(start) - 5)]
        train = x.loc[(x.end.fillna("99999999") < cutoff) & x.y.notna()]
        w = np.zeros(len(FACTORS))
        if train.dt.nunique() >= 50:
            X = train[FACTORS].to_numpy(dtype=float) - 0.5
            y = train.y.clip(-0.1, 0.1)
            y = y - y.groupby(train.dt).transform("mean")
            w = np.linalg.solve(
                X.T @ X + 100 * np.eye(X.shape[1]), X.T @ y.to_numpy(dtype=float)
            )
        weights.append(
            dict(
                quarter=str(q),
                cutoff=cutoff,
                latest=train.end.max() if len(train) else None,
                n=len(train),
                **dict(zip(FACTORS, w)),
            )
        )
        result.loc[g.index] = (g[FACTORS].to_numpy(dtype=float) - 0.5) @ w
    return result, pd.DataFrame(weights)


def select9(x, field, weight=0.2):
    score = x[field] if field != "learned" else x.groupby("dt")[field].rank(pct=True)
    return (
        x.assign(score=(1 - weight) * x.leader + weight * score)
        .sort_values(["dt", "score", "ts_code"], ascending=[True, False, True])
        .drop_duplicates("dt")
    )


def defense(targets, close, mood, level):
    # Yesterday's broad weakness plus ETF below MA20. Stop until next month.
    weak = close.shift(1) < close.rolling(20).mean().shift(1)
    prior = mood.reindex(close.index).shift(1)
    out = {}
    month = None
    for d, t in targets.items():
        if month != d[:6]:
            month = d[:6]
            stopped = False
        if t and weak.loc[d, t] and prior.loc[d] < level:
            stopped = True
        out[d] = None if stopped else t
    return out


@dataclass
class Adaptive(v8.Allocation):
    moods: dict = None

    def weight(self, code, d, dd):
        w = super().weight(code, d, dd)
        m = self.moods.get(d, np.nan)
        if m < 0.30:
            return w * 0.5
        return w


def run():
    OUT.mkdir(exist_ok=True)
    env, base, o, plans, x, close = v8.setup()
    flags = v8.regimes()
    days = env[0]
    with connect(4) as c:
        x = panel(c, x)
        measured = [j for cols in GROUPS.values() for j in cols] + ["warning"]
        coverage = x[measured].notna().groupby(x.dt).sum()
        coverage.to_csv(OUT / "coverage.csv")
        market = mood(c)
        market.to_csv(OUT / "market.csv")
        x = scores(x)
        x = x[
            x.trend
            & (x.bounce >= 0.01)
            & (x.change5 < 0.08)
            & (x.relative > 0)
            & x.heat.ge(0.8)
            & x.gain.between(-0.03, 0.04)
        ].copy()
        target = labels(c, x, days)
    x = x.merge(target, on=["dt", "ts_code"], validate="1:1")
    x["learned"], coeff = expanding(x, days)
    coeff.to_csv(OUT / "folds.csv", index=False)
    x["mix"] = x[FACTORS].mean(axis=1)
    x = x.drop(columns=["y", "end"])
    x["mood"] = x.prev.map(market.mood)
    x.to_parquet(OUT / "candidates.parquet", index=False)
    pool = v8.gate(x, flags)
    clean = pool[pool.warning.ne(1)]
    baseplan = v8.gate(plans["surge"], flags)
    candidates = {"v8": baseplan, "warnings": select9(clean, "mix", 0)}
    for field in FACTORS + ["mix", "learned"]:
        candidates[field] = select9(clean, field)
    for w in [0.1, 0.3]:
        candidates[f"mix{w}"] = select9(clean, "mix", w)
    candidates["mood"] = select9(clean[clean.mood.ge(0.3)], "mix")
    candidates["recovery"] = select9(
        x[
            (
                x.prev.isin(flags.index[flags.bull]) & x.mood.ge(0.65)
                | x.prev.isin(flags.index[flags.confirm])
            )
            & x.warning.ne(1)
        ],
        "mix",
    )
    for field in ["flow_score", "learned", "mix"]:
        for w in [0.1, 0.2, 0.3]:
            candidates[f"raw_{field}_{w}"] = select9(pool, field, w)
    for level in [0.2, 0.3, 0.4]:
        candidates[f"flow_mood{level}"] = select9(
            pool[pool.mood.ge(level)], "flow_score"
        )
    v8.early_flow.extend(env, list(candidates.values()))
    result = {}
    o = replace(o, fund_weight=0.60, budget=0.20)

    def test(name, plan, overlay=o, account=env, save=False, **kw):
        metrics, pnl = v8.simulate(
            account,
            base,
            overlay,
            plan,
            save=name if save else None,
            output_dir=OUT,
            **kw,
        )
        result[name] = metrics
        return pnl

    for name, q in candidates.items():
        test(name, q, save=True)
        q.to_csv(OUT / (name + "_signals.csv"), index=False)
        test(name + "_stocks", q, replace(o, targets={}))
        test(
            name + "_stocks_stress",
            q,
            replace(o, targets={}),
            policy=Policy(delay=1, participation=0.001, slippage=0.003),
        )
    adaptive = Adaptive(
        **vars(o), moods=market.mood.reindex(close.index).shift(1).to_dict()
    )
    for name in ["v8", "learned", "raw_flow_score_0.2", "mood"]:
        test(name + "_adaptive", candidates[name], adaptive, save=True)
        test(
            name + "_adaptive_stress",
            candidates[name],
            adaptive,
            policy=Policy(delay=1, participation=0.001, slippage=0.003),
        )
    nav = pd.read_csv(OUT / "v8_nav.csv")
    ref = pd.read_csv(v8.OUT / "budget0.2_nav.csv")
    np.testing.assert_allclose(nav.equity, ref.equity, atol=0.01, rtol=0)
    assert nav.day.equals(ref.day)
    for level in [0.2, 0.3, 0.4]:
        safe = replace(o, targets=defense(o.targets, close, market.mood, level))
        for name in ["v8", "mix", "learned", "recovery"]:
            test(name + "_def" + str(level), candidates[name], safe, save=True)
    for name, q in candidates.items():
        test(
            name + "_stress",
            q,
            policy=Policy(delay=1, participation=0.001, slippage=0.003),
        )
        for start in ["20260101", "20260701"]:
            test(
                name + "_" + start,
                q,
                account=([d for d in days if d >= start], *env[1:]),
            )
    z = pd.DataFrame(result).T
    z.to_csv(OUT / "results.csv")
    report(z, candidates)
    return z


def block_delta(a, b, block=20):
    """Paired circular bootstrap, difference in cumulative returns."""
    if not a.index.equals(b.index):
        raise ValueError("unaligned sessions")
    r = np.log(np.column_stack([a, b]) / 50000)
    r = np.diff(r, axis=0, prepend=np.zeros((1, 2)))
    n = len(r)
    starts = np.random.default_rng(42).integers(
        n, size=(2000, (n + block - 1) // block)
    )
    ids = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    boot = np.exp(r[ids].sum(axis=1))
    return np.quantile(boot[:, 1] - boot[:, 0], [0.025, 0.5, 0.975])


def report(z, candidates):
    def nav(k):
        return pd.read_csv(OUT / (k + "_nav.csv"), index_col="day").equity

    old = nav("v8")
    lines = [
        "# 猎龙台 V9 多源对照",
        "",
        "2025-07-01 至 2026-12-25，初始 5 万元。沿用 V8 手续费、整手、涨跌停、流动性和共享现金约束。每项均为历史模拟。压力场景同时延迟一分钟、参与率降到 0.1%、滑点升至 0.3%。重新起投列从 2026 年初空仓开始，保留历史特征。",
        "",
        "|方案|累计|回撤|平均仓位|股票平仓|纯股票|压力|重新起投|26下|配对差值中间95%范围|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = []
    for name in candidates:
        r = z.loc[name]
        new = nav(name)
        lo, mid, hi = block_delta(old, new)
        rows.append((name, lo, mid, hi))
        lines.append(
            f"|{name}|{r.ret:.2%}|{r.dd:.2%}|{r.exposure:.2%}|{r.n:.0f}|{z.loc[name+'_stocks','ret']:.2%}|{z.loc[name+'_stress','ret']:.2%}|{z.loc[name+'_20260101','ret']:.2%}|{r.h3:.2%}|{lo:+.2%} 至 {hi:+.2%}|"
        )
    pd.DataFrame(rows, columns=["model", "low", "median", "high"]).to_csv(
        OUT / "blocks.csv", index=False
    )
    lines += [
        "",
        "raw 表示不使用公告否决。mix 为五组分位平均，learned 为季度扩窗岭回归，后缀为新评分权重。无权重后缀时默认 20%。warnings 只做公告过滤。flow_mood 使用资金流和情绪门槛。",
        "",
        "差值为同步抽取 20 日连续收益块、循环拼接 2000 次后的组合累计收益差。只反映已实现路径的不确定性，未校正多重选优，不能推断未来盈利概率。季度训练隔离五个交易日，但整段历史已用于规则设计。",
        "",
        "## 归因与风险实验",
        "",
        "|方案|收益|回撤|原股票已实现|新股票已实现|ETF 已实现|期末浮盈亏|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in z.iterrows():
        if k in candidates or "_def" in k or "_adaptive" in k:
            lines.append(
                f"|{k}|{r.ret:.2%}|{r.dd:.2%}|{r.base:.0f}|{r.extra:.0f}|{r.etf:.0f}|{r.unrealized:.0f}|"
            )
    (OUT / "多源回测.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    print(
        run().loc[
            ["v8", "raw_mix_0.1", "raw_learned_0.2", "raw_learned_0.3"],
            ["ret", "dd", "h3"],
        ]
    )
