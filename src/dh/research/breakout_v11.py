"""Walk-forward breakouts with minute fill constraints and shared stock cash."""

from dataclasses import replace, dataclass
import numpy as np
import pandas as pd
import lightgbm as lgb
from dh.research import active_rotation as v8, early_models as timed, early_flow
from dh.data.duck import src, connect, DERIVED_DIR
from dh.sim.minute_fills import Policy

OUT = DERIVED_DIR / "breakout_v11"
FIELDS = timed.BASE + timed.THEME + ["edge", "chg", "advance", "tight", "slope"]


def dataset():
    OUT.mkdir(exist_ok=True)
    timed.snapshots()
    with connect(5) as c:
        c.execute("pragma disable_progress_bar;set memory_limit='5GB'")
        c.read_parquet(
            [str(timed.OUT / f"s{t}.parquet") for t in timed.TIMES]
        ).create_view("snaps")
        c.read_parquet(str(timed.RAW)).create_view("m")
        c.execute(
            f"""create temp table hist as
        select d.ts_code,d.trade_date,d.close*a.adj_factor px,max(d.high*a.adj_factor) over w resistance,
        min(d.low*a.adj_factor) over w floor20,lag(d.close*a.adj_factor,5) over(partition by d.ts_code order by trade_date) lag5
        from {src('daily')} d join {src('adj_factor')} a using(ts_code,trade_date)
        where trade_date>='20241101' and (ts_code like '60%.SH' or ts_code like '00%.SZ')
        window w as (partition by ts_code order by trade_date rows between 19 preceding and current row)"""
        )
        c.execute(
            """create temp table pool as select s.ts_code,s.dt,s.prev,s.known,s.adj_factor,
          """
            + ",".join("s." + k for k in timed.BASE + timed.THEME)
            + """,
          s.pre_close*(1+gain) price,price*s.adj_factor/h.resistance-1 edge,
          h.px/h.lag5-1 chg,gain-gap advance,h.floor20/h.resistance tight,
          gain-opening_gain slope,least(round(s.up_limit*100)-1,floor(price*101+1e-7)) cap
          from snaps s join hist h on h.ts_code=s.ts_code and h.trade_date=s.prev
          where s.distance>0 and s.relative>0 and edge>=-.02 and price<=98"""
        )
        # First minute permitting one lot; price includes modeled slippage.
        c.execute(
            """create temp table buys as
          select p.ts_code,p.dt,p.decision,arg_min(least(p.cap,ceil(m.amount/m.vol*100.1-1e-8)),minute_no)/100 cost
          from pool p join m using(ts_code,dt)
          where m.minute_no between decision+1 and decision+5 and round(m.high*100)<=p.cap and m.vol>=20000
          and m.amount/m.vol between m.low-.005 and m.high+.005 group by 1,2,3"""
        )
        c.execute(
            f"""create temp table sells as
          select m.ts_code,m.dt,arg_min(greatest(round(l.down_limit*100)+1,floor(m.amount/m.vol*99.9+1e-8)),minute_no)/100 *a.adj_factor proceeds
          from m join {src("stk_limit")} l on m.ts_code=l.ts_code and m.dt=l.trade_date
          join {src("adj_factor")} a on a.ts_code=m.ts_code and a.trade_date=m.dt
          where minute_no between 31 and 35 and m.vol>=20000 and round(m.low*100)>round(l.down_limit*100)
          and m.amount/m.vol between m.low-.005 and m.high+.005 group by 1,2,a.adj_factor"""
        )
        x = c.execute(
            """select p.*, (b.cost is not null)::int filled,
          s.proceeds/(b.cost*p.adj_factor)-1-.002 as net
          from pool p left join buys b using(ts_code,dt,decision)
          left join sells s on s.ts_code=p.ts_code and s.dt=p.known
          order by p.dt,p.decision,p.ts_code"""
        ).fetch_df()
    assert not x.duplicated(["ts_code", "dt", "decision"]).any()
    x.to_parquet(OUT / "training.parquet", index=False)
    print(len(x), x.filled.mean(), x.net.describe())


def walk(x, out_dir=OUT):
    if not (x.prev < x.dt).all():
        raise ValueError("future features")
    dates = sorted(x.dt.unique())
    parts = []
    audit = []
    for q, g in x[x.dt >= "20250701"].groupby(pd.to_datetime(x.dt).dt.to_period("Q")):
        cut = dates[dates.index(g.dt.min()) - 5]
        train = x[x.known.fillna("99999999") < cut]
        sold = train[train.net.notna()]
        out = g[
            [
                "ts_code",
                "dt",
                "prev",
                "decision",
                "gain",
                "price",
                "edge",
                "relative",
                "abnormal",
                "retreat",
                "slope",
                "distance",
            ]
        ].copy()
        for key, rows, y in [
            ("fill", train, train.filled),
            ("loss", sold, (sold.net < -0.02).astype(int)),
            ("profit", sold, sold.net.clip(-0.10, 0.10)),
        ]:
            cls = lgb.LGBMRegressor if key == "profit" else lgb.LGBMClassifier
            model = cls(
                n_estimators=65,
                num_leaves=12,
                learning_rate=0.05,
                min_child_samples=150,
                random_state=11,
                n_jobs=5,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
            model.fit(rows[FIELDS], y)
            out[key] = (
                model.predict(g[FIELDS])
                if key == "profit"
                else model.predict_proba(g[FIELDS])[:, 1]
            )
        out["score"] = out.fill * (out.profit - 0.02 * out.loss)
        parts.append(out)
        audit.append(
            dict(
                quarter=str(q),
                start=g.dt.min(),
                last=train.known.max(),
                n=len(train),
                filled=train.filled.sum(),
                sold=len(sold),
            )
        )
    pd.DataFrame(audit).to_csv(out_dir / "folds.csv", index=False)
    pred = pd.concat(parts)
    pred.to_parquet(out_dir / "pred.parquet", index=False)
    return pred


def choose(x, metric="score"):
    return x.sort_values(
        ["dt", "decision", metric, "ts_code"], ascending=[True, True, False, True]
    ).drop_duplicates("dt")[["ts_code", "dt", "decision"]]


def plans(x, orig, flags):
    hot = x[
        x.gain.between(0.02, 0.04) & x.abnormal.ge(1.5) & x.retreat.ge(-0.01)
    ].copy()
    strong = hot[hot.edge.ge(0)]
    confirm = strong[
        (strong.decision > 35) & (strong.slope >= 0.003) & (strong.distance < 0.02)
    ]
    pools = {
        "cross": choose(strong, "relative"),
        "confirm": choose(confirm),
        "net": choose(hot[hot.profit > 0]),
        "risk": choose(hot[hot.score > 0]),
        "trend": choose(v8.gate(strong, flags)),
        "retest": choose(v8.gate(hot[hot.edge.lt(0)], flags)),
    }
    result = {"original": orig}
    for k, q in pools.items():
        result[k] = pd.concat([orig, q]).drop_duplicates("dt")
    for mode in ["rising", "bull", "macd", "momentum"]:
        result[mode] = pd.concat(
            [orig, choose(v8.gate(confirm, flags, mode))]
        ).drop_duplicates("dt")
    momentum = v8.gate(confirm, flags, "momentum")
    for name, sub, metric in [
        ("relative", momentum, "relative"),
        ("late60", momentum[momentum.decision == 60], "score"),
        ("late45", momentum[momentum.decision == 45], "score"),
    ]:
        result[name] = pd.concat([orig, choose(sub, metric)]).drop_duplicates("dt")
    return result


def extend(env, groups):
    days = env[0]
    keys = pd.concat(groups).drop_duplicates(["ts_code", "dt"])
    windows = pd.DataFrame(
        [
            (code, days[j])
            for code, d in keys.groupby("ts_code").dt.min().items()
            for j in range(days.index(d), len(days), 45)
        ],
        columns=["ts_code", "dt"],
    )
    early_flow.extend(env, [windows])
    with connect(4) as c:
        c.register("wanted", keys)
        c.read_parquet(str(timed.RAW)).create_view("mm")
        bars = c.execute(
            """select m.* from mm m semi join wanted k using(ts_code,dt)
            where minute_no between 42 and 66"""
        ).fetch_df()
    for r in bars.itertuples():
        env[2].setdefault((r.ts_code, r.dt), {})[r.minute_no] = r


@dataclass
class Sized(v8.Allocation):
    late: frozenset = frozenset()
    portion: float = 0.10

    def weight(self, code, d, dd):
        if (code, d) in self.late:
            return self.portion
        return super().weight(code, d, dd)


def evaluate():
    env, base, b, _ = v8.pf.prepare()
    flags = v8.regimes()
    orig = v8.gate(v8.select(v8.features(), "surge"), flags)[["ts_code", "dt"]].assign(
        decision=35
    )
    x = pd.read_parquet(OUT / "pred.parquet")
    groups = plans(x, orig, flags)
    v9 = pd.read_csv(
        DERIVED_DIR / "multi_v9/raw_learned_0.2_signals.csv", dtype={"dt": str}
    )[["dt", "ts_code"]].assign(decision=35)
    late = groups["momentum"].query("decision>35")
    groups["v9"] = v9
    groups["v9plus"] = pd.concat([v9, late]).drop_duplicates("dt")
    extend(env, list(groups.values()))
    allocation = Sized(
        b.roles, b.breadth, {}, True, True, True, budget=0.2, moving=v8.stops()
    )
    z = {}

    def trial(
        name,
        plan,
        age=5,
        policy=Policy(),
        budget=0.2,
        account=env,
        save=False,
        omit=(),
        portion=0.20,
    ):
        clocks = {
            (r.ts_code, r.dt): int(r.decision)
            for r in plan.itertuples()
            if r.ts_code not in base.get(r.dt, [])
        }
        z[name], pnl = v8.simulate(
            account,
            base,
            replace(
                allocation,
                budget=budget,
                late=frozenset(k for k, t in clocks.items() if t > 35),
                portion=portion,
            ),
            plan,
            entry_times=clocks,
            max_age=age,
            policy=policy,
            output_dir=OUT,
            cache_horizon=len(env[0]),
            save=name if save else None,
            omit=omit,
        )
        return pnl

    stress = Policy(delay=1, participation=0.001, slippage=0.003)
    for key, plan in groups.items():
        if key in ["relative", "late60", "late45"]:
            trial(key, plan, 3, portion=0.05, save=True)
            trial(key + "_stress", plan, 3, stress, portion=0.05)
            continue
        trial(key, plan, save=True)
        trial(key + "_stress", plan, policy=stress)
    for key in ["confirm", "rising", "bull", "macd", "momentum"]:
        for age in [1, 3]:
            trial(key + str(age), groups[key], age, save=True)
            trial(key + str(age) + "_stress", groups[key], age, stress)
    for age in [1, 2, 3, 4, 5, 6, 7, 8, 10]:
        key = f"hold{age}"
        trial(key, orig, age, save=True)
        trial(key + "_stress", orig, age, stress)
    for k in ["bull", "rising", "momentum", "confirm"]:
        for portion in [0.05, 0.1, 0.15]:
            name = k + "_size" + str(portion)
            trial(name, groups[k], 3, portion=portion, save=True)
            trial(name + "_stress", groups[k], 3, stress, portion=portion)
    for k, plan, age in [
        ("original", orig, 5),
        ("hold3", orig, 3),
        ("bull3", groups["bull"], 3),
    ]:
        pnl = trial(k, plan, age, save=True)
        for count in [1, 3, 5]:
            trial(
                k + "_omit" + str(count), plan, age, omit=set(pnl.nlargest(count).index)
            )
        for budget in [0.175, 0.225]:
            trial(k + "_budget" + str(budget), plan, age, budget=budget, portion=budget)
        for start in ["20260101", "20260701"]:
            trial(
                k + "_" + start,
                plan,
                age,
                account=([d for d in env[0] if d >= start], *env[1:]),
            )
        for tag, pol in [
            ("delay", Policy(delay=1)),
            ("slip", Policy(slippage=0.003)),
            ("thin", Policy(participation=0.001)),
        ]:
            trial(k + "_" + tag, plan, age, pol)
    for k, plan, portion in [
        ("late60", groups["late60"], 0.05),
        ("focused", groups["momentum"], 0.05),
        ("v9short", v9, 0.2),
        ("v9small", groups["v9plus"], 0.05),
    ]:
        plan.to_csv(OUT / (k + "_plan.csv"), index=False)
        pnl = trial(k, plan, 3, portion=portion, save=True)
        trial(k + "_stress", plan, 3, stress, portion=portion)
        for count in [1, 3, 5]:
            trial(
                k + "_omit" + str(count),
                plan,
                3,
                omit=set(pnl.nlargest(count).index),
                portion=portion,
            )
        for age in [2, 4]:
            trial(k + "_age" + str(age), plan, age, portion=portion)
        for start in ["20260101", "20260701"]:
            trial(
                k + "_" + start,
                plan,
                3,
                account=([d for d in env[0] if d >= start], *env[1:]),
                portion=portion,
            )
    for portion in [0.04, 0.06, 0.1]:
        trial("late60_size" + str(portion), groups["late60"], 3, portion=portion)
    for tag, policy in [
        ("delay", Policy(delay=1)),
        ("thin", Policy(participation=0.001)),
        ("slip", Policy(slippage=0.003)),
    ]:
        trial("late60_" + tag, groups["late60"], 3, policy, portion=0.05)
    ref = pd.read_csv(DERIVED_DIR / "dragons_v10/stock_v8_normal_nav.csv")
    nav = pd.read_csv(OUT / "original_nav.csv")
    np.testing.assert_allclose(ref.equity, nav.equity, atol=0.01, rtol=0)
    assert ref.day.equals(nav.day)
    frame = pd.DataFrame(z).T
    frame.to_csv(OUT / "results.csv")
    report(frame)
    return frame


def report(frame):
    from dh.research.multisource import block_delta

    def nav(k):
        return pd.read_csv(OUT / (k + "_nav.csv"), index_col="day").equity

    old = nav("original")
    lines = [
        "# 猎龙台 V11 · 突破成交与纯股票复盘",
        "",
        "2025-07-01 至 2026-12-25，5 万元起始资金。股票共享现金，不含 ETF。压力测试延迟一分钟、每分钟成交参与率降至 0.1%、滑点增至 0.3%。收益包含持仓市值。",
        "",
        "V8 报告中的原版 51.62% 对应股票加 ETF 的历史基准。V8 增强组合为 91.11%。本表以 V8 短线预算 20% 的纯股票账户为对照，同期收益 30.60%。",
        "",
        "|方案|累计|压力收益|最大回撤|平仓|平均仓位|盈利月|25下|26上|26下|与 V8 纯股票收益差中间 95% 范围|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, label in [
        ("original", "V8 纯股票（短线预算 20%）"),
        ("v9", "V9 学习排序"),
        ("cross", "直接追突破"),
        ("confirm", "延后确认"),
        ("hold3", "只缩短趋势仓"),
        ("focused", "小仓确认"),
        ("relative", "改用相对强度"),
        ("late45", "只补 09:45"),
        ("late60", "只补 10:00"),
        ("v9small", "V9 小仓确认"),
        ("v9plus", "V9 大仓确认"),
    ]:
        r = frame.loc[k]
        lo, mid, hi = block_delta(old, nav(k))
        lines.append(
            f"|{label}|{r.ret:.2%}|{frame.loc[k+'_stress','ret']:.2%}|{r.dd:.2%}|{r.n:.0f}|{r.exposure:.2%}|{r.positive:.0f}|{r.h1:.2%}|{r.h2:.2%}|{r.h3:.2%}|{lo:+.2%} 至 {hi:+.2%}|"
        )
    lines += [
        "",
        "配对抽取 20 个交易日的连续收益块 2000 次。区间含零意味着当前样本不足以确认优势。各方案使用同一段历史做研究，存在多次试验选优偏差。",
        "",
        "小仓确认在原趋势信号空缺、大盘前一日 20 日和 60 日涨幅均为正时，按时间顺序尝试补单。09:45 或 10:00 观察，涨幅 2%–4%，超过前 20 日最高价，强于行业、站上成交均价、量能放大、回落有限。限价可比观察价高 1%，实际成交涨幅可能超过 4%。预算为净值 5%，趋势仓和补充仓最迟第 3 个交易日开始尝试退出。原首板策略卖点保持不变。",
        "",
        "V9 大仓确认用 V9 排序、20% 补仓预算和第 5 日退出。仓位、卖点均有变化，不能把组合收益全归于模型。",
        "",
        "## 全部实验",
        "",
        "|方案|收益|最大回撤|平仓|费用|期末持仓|缺报价持仓日|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in frame.iterrows():
        lines.append(
            f"|{k}|{r.ret:.2%}|{r.dd:.2%}|{r.n:.0f}|{r.fees:.2f}|{r.open_end:.0f}|{r.stale:.0f}|"
        )
    (OUT / "突破复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def run():
    dataset()
    walk(pd.read_parquet(OUT / "training.parquet"))
    return evaluate()


if __name__ == "__main__":
    run()
