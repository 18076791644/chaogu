"""Test leader continuation and trailing exits in a stock-only account."""

from dataclasses import replace
import pandas as pd
import numpy as np
from dh.research import active_rotation as v8, breakout_v11 as v11, early_flow
from dh.data.duck import src, connect, DERIVED_DIR
from dh.sim.minute_fills import Policy, match

OUT = DERIVED_DIR / "leader_v12"


def audit():
    orders = pd.read_csv(
        v11.OUT / "late60_orders.csv", dtype={"entry": str, "day": str}
    )
    buys = orders[(orders.side == "buy") & orders.qty.gt(0)].drop(columns="pnl")
    sells = (
        orders[orders.side == "sell"]
        .groupby(["entry", "code"])
        .agg(pnl=("pnl", "sum"), exit=("day", "max"))
    )
    trades = buys.join(sells, on=["entry", "code"])
    trades["return_pct"] = trades.pnl / (trades.amount + trades.fee)
    with connect(4) as c:
        c.register("orders", trades)
        c.read_parquet(str(early_flow.RAW)).create_view("m")
        c.execute(
            f"""create temp table h as select d.ts_code,d.trade_date,d.close*a.adj_factor px,
           a.adj_factor as adj, max(d.close*a.adj_factor) over w peak,
           arg_max(d.trade_date,d.close*a.adj_factor) over w peak_day,
           count(*) over w n
           from {src("daily")} d join {src("adj_factor")} a using(ts_code,trade_date)
           where trade_date>='20250701' and (ts_code like '60%.SH' or ts_code like '00%.SZ')
           window w as (partition by ts_code order by trade_date rows between current row and 20 following)"""
        )
        t = c.execute(
            """select o.*,h.peak/(o.amount/o.qty*h.adj)-1 as potential,h.peak_day from orders o join h
        on h.ts_code=o.code and h.trade_date=o.entry where h.n=21"""
        ).fetch_df()
        t.to_csv(OUT / "trade_audit.csv", index=False)
        cohort = c.execute(
            f"""select h.ts_code,h.trade_date,h.peak/h.px-1 as rise,h.peak_day,
        l.limit_times, m.close as price, l2.up_limit, m.close/l2.pre_close-1 as gain, m.close>=l2.up_limit sealed,
        o.code is not null bought
        from h join {src("limit_list_d")} l using(ts_code,trade_date)
        join {src("stk_limit")} l2 using(ts_code,trade_date)
        left join m on m.ts_code=h.ts_code and m.day=h.trade_date and m.minute_no=35
        left join orders o on o.code=h.ts_code and o.entry=h.trade_date
        where h.n=21 and l."limit"='U' and l.limit_times=1 and h.peak>=1.5*h.px"""
        ).fetch_df()
        c.register("events", cohort)
        bars = c.execute(
            """select m.* from m semi join events e on e.ts_code=m.ts_code and e.trade_date=m.day
        where minute_no between 36 and 40"""
        ).fetch_df()
    paths = {}
    for row in bars.itertuples():
        paths.setdefault((row.ts_code, row.day), {})[row.minute_no] = row

    def check(row):
        if not np.isfinite(row.price + row.up_limit) or row.price <= 0:
            return "missing"
        if row.sealed:
            return "sealed"
        limit = min(round(row.up_limit * 100) - 1, int(row.price * 101 + 1e-7))
        if limit > 9900:
            return "budget"
        qty, _, _ = match(
            paths.get((row.ts_code, row.trade_date), {}), 36, 100, limit, True, Policy()
        )
        return "filled" if qty == 100 else "unfilled"

    cohort["status"] = [check(r) for r in cohort.itertuples()]
    cohort.to_csv(OUT / "missed.csv", index=False)


def screen():
    x = pd.read_parquet(
        v8.book.DATA,
        columns=[
            "ts_code",
            "dt",
            "prev",
            "sector",
            "px",
            "pre_close",
            "cash5",
            "gain",
            "gap",
            "circ_mv",
            "volume_ratio",
            "streak",
            "crossed",
            "sealed",
            "hot",
            "open_times",
        ],
    )
    x = x.merge(
        pd.read_parquet(
            early_flow.DATA,
            columns=["ts_code", "dt", "breakout", "vr", "strength", "prior_seal"],
        ),
        on=["ts_code", "dt"],
        validate="1:1",
    )
    g = x.groupby(["dt", "sector"])
    x["breadth"] = g.gain.transform("mean")
    x["sector_rank"] = x.groupby("dt").breadth.rank(pct=True)
    x["lead"] = g.gain.rank(pct=True)
    x["liquid"] = x.groupby("dt").cash5.rank(pct=True)
    x["small"] = 1 - x.groupby("dt").circ_mv.rank(pct=True)
    x["sz"] = x.ts_code.str.startswith(("000", "002", "003"))
    x["score"] = x[["sector_rank", "lead", "liquid", "small"]].mean(axis=1)
    x["score"] += 0.1 * x.hot.notna() + 0.1 * x.breakout
    x = x[
        x.gain.lt(0.095)
        & x.px.between(2, 15)
        & x.cash5.ge(5e6)
        & x.strength.gt(0)
        & x.circ_mv.lt(1e6)
    ]
    first = (
        x.streak.eq(1)
        & x.crossed
        & x.volume_ratio.between(1.2, 4.6, inclusive="neither")
        & x.gap.gt(0)
        & x.gain.gt(0)
    )
    new = (
        x.breakout
        & ~x.sealed
        & ~x.prior_seal
        & x.gain.between(0.02, 0.095)
        & x.vr.between(1.2, 4.6)
        & x.sector_rank.ge(0.7)
    )
    plans = {}
    for name, mask in [
        ("book", first & x.sz),
        ("both", first),
        ("early", new & x.sz),
        ("launch", new),
        ("leader", new & x.lead.gt(0.9) & x.circ_mv.lt(5e5)),
        ("momentum", new & x.gain.ge(0.05)),
        (
            "relay",
            x.streak.eq(1)
            & x.gap.gt(0)
            & x.gain.gt(0.02)
            & x.sector_rank.ge(0.7)
            & x.open_times.le(2),
        ),
    ]:
        plans[name] = (
            x[mask]
            .sort_values(["dt", "score", "ts_code"], ascending=[True, False, True])
            .drop_duplicates("dt")
            .assign(decision=35)
        )
    return plans


def moving(days):
    with connect(4) as c:
        a = c.execute(
            f"""select ts_code,trade_date,close*adj_factor px,
        avg(close*adj_factor) over w3 ma3,avg(close*adj_factor) over w5 ma5,
        avg(close*adj_factor) over w10 ma10 from {src("daily")} d join {src("adj_factor")} a using(ts_code,trade_date)
        where trade_date>='20250501' and (ts_code like '60%.SH' or ts_code like '00%.SZ')
        window w3 as (partition by ts_code order by trade_date rows between 2 preceding and current row),
        w5 as (partition by ts_code order by trade_date rows between 4 preceding and current row),
        w10 as (partition by ts_code order by trade_date rows between 9 preceding and current row)"""
        ).fetch_df()
    return {
        n: set(zip(a.loc[a.px < a[n], "ts_code"], a.loc[a.px < a[n], "trade_date"]))
        for n in ["ma3", "ma5", "ma10"]
    }


def follow(days, ma, mode, market):
    prev = dict(zip(days[1:], days))

    def clock(code, d, age, pos, b, path, sealed):
        if mode.startswith("runner"):
            prevbar = market.get((code, prev[d]))
            if not prevbar:
                return None
            gain = (
                prevbar.close * prevbar.adj / pos["adj"] * pos["qty"] / pos["cost"] - 1
            )
            pos["peak_gain"] = max(pos.get("peak_gain", 0), gain)
            if pos["peak_gain"] < 0.10:
                return None
            if sealed:
                return 0
            if gain < pos["peak_gain"] - 0.08:
                return 31
            return 31 if (code, prev[d]) in ma[mode[6:]] else 0
        if mode.startswith("trail"):
            prevbar = market.get((code, prev[d]))
            if not prevbar:
                return None
            gain = (
                prevbar.close * prevbar.adj / pos["adj"] * pos["qty"] / pos["cost"] - 1
            )
            if gain < 0.10:
                return None
            if sealed:
                return 0
            return 31 if (code, prev[d]) in ma[mode[5:]] else 0
        if sealed:
            return 0
        if mode == "seal":
            return 31
        return 31 if (code, prev[d]) in ma[mode] else 0

    return clock


def run():
    OUT.mkdir(exist_ok=True)
    audit()
    env, base, b, _ = v8.pf.prepare()
    days = env[0]
    groups = screen()
    flags = v8.regimes()
    for k, plan in list(groups.items()):
        groups[k + "_bull"] = v8.gate(plan, flags, "bull")
    for key in ["late60", "v9small"]:
        groups[key] = pd.read_csv(v11.OUT / (key + "_plan.csv"), dtype={"dt": str})
    groups["v9"] = pd.read_csv(
        DERIVED_DIR / "multi_v9/raw_learned_0.2_signals.csv", dtype={"dt": str}
    ).assign(decision=35)
    groups["v9plus"] = pd.concat(
        [groups["v9"], groups["late60"].query("decision>35")]
    ).drop_duplicates("dt")
    groups["base"] = pd.DataFrame(columns=["dt", "ts_code", "decision"])
    all_base = pd.DataFrame(
        [(d, c, 35) for d, cs in base.items() for c in cs],
        columns=["dt", "ts_code", "decision"],
    )
    v11.extend(env, [*groups.values(), all_base])
    ma = moving(days)
    o = v11.Sized(
        b.roles, b.breadth, {}, True, True, True, budget=0.2, moving=v8.stops()
    )
    z = {}

    def test(
        k,
        plan,
        mode="",
        w=0.2,
        policy=Policy(),
        save=False,
        original=True,
        age=3,
        omit=(),
        account=env,
        late=0.05,
    ):
        clocks = {
            (r.ts_code, r.dt): int(r.decision)
            for r in plan.itertuples()
            if r.ts_code not in base.get(r.dt, [])
        }
        overlay = replace(
            o,
            budget=w,
            late=frozenset(k for k, t in clocks.items() if t > 35),
            portion=late,
        )
        z[k], pnl = v8.simulate(
            account,
            base if original else {},
            overlay,
            plan,
            entry_times=clocks,
            policy=policy,
            max_age=age,
            output_dir=OUT,
            cache_horizon=len(days),
            save=k if save else None,
            omit=omit,
            exit_override=follow(days, ma, mode, env[1]) if mode else None,
        )
        return pnl

    for k, plan in groups.items():
        for mode in ["", "seal", "ma3", "ma5", "ma10"]:
            test(
                k + "_" + mode,
                plan,
                mode,
                original=k in ["base", "late60", "v9", "v9small", "v9plus"],
            )
    for key in ["book", "both", "relay", "momentum_bull"]:
        for mode in ["", "seal", "ma5"]:
            for w in [0.1, 0.2, 0.3]:
                test(
                    key + mode + "mix" + str(w),
                    pd.concat([groups["late60"], groups[key]]).drop_duplicates("dt"),
                    mode,
                    w,
                )
    for name in ["late60", "v9", "v9plus", "v9small"]:
        for mode in ["", "trailma3", "trailma5", "trailma10"]:
            for w in [0.2, 0.3, 0.4, 0.5]:
                test(f"{name}_{mode}_{w}", groups[name], mode, w, late=min(0.2, w / 2))
    stress = Policy(delay=1, participation=0.001, slippage=0.003)
    for name in ["late60", "v9", "v9plus", "v9small"]:
        for mode in ["runnerma5", "runnerma10"]:
            for w in [0.2, 0.25, 0.3, 0.4, 0.5]:
                key = f"{name}_{mode}_{w}"
                test(key, groups[name], mode, w, late=min(0.2, w / 2))
                test(
                    key + "_stress",
                    groups[name],
                    mode,
                    w,
                    policy=stress,
                    late=min(0.2, w / 2),
                )
    for name, mode, w, late in [
        ("late60", "", 0.2, 0.05),
        ("v9plus", "trailma5", 0.5, 0.2),
        ("v9plus", "runnerma5", 0.3, 0.15),
        ("v9", "runnerma5", 0.25, 0.05),
        ("v9", "", 0.25, 0.05),
        ("v9plus", "", 0.2, 0.2),
        ("late60", "runnerma5", 0.2, 0.05),
    ]:
        key = name + "_" + mode + "_" + str(w) + "_check"
        plan = groups[name]
        plan[["ts_code", "dt", "decision"]].to_csv(
            OUT / (key + "_plan.csv"), index=False
        )
        pnl = test(key, plan, mode, w, late=late, save=True)
        test(key + "_stress", plan, mode, w, policy=stress, late=late, save=True)
        for num in [1, 3, 5]:
            test(
                key + "_omit" + str(num),
                plan,
                mode,
                w,
                omit=set(pnl.nlargest(num).index),
                late=late,
            )
        for start in ["20260101", "20260701"]:
            test(
                key + "_" + start,
                plan,
                mode,
                w,
                account=([d for d in days if d >= start], *env[1:]),
                late=late,
            )
    for w in [0.15, 0.175, 0.2, 0.225, 0.25, 0.3]:
        for late in [0.05, 0.1, 0.15, 0.2, 0.25]:
            for age in [2, 3, 4, 5]:
                name = f"size_{w}_{late}_{age}"
                test(name, groups["v9plus"], w=w, late=late, age=age)
                test(
                    name + "_stress",
                    groups["v9plus"],
                    w=w,
                    late=late,
                    age=age,
                    policy=stress,
                )
    for name in ["v9plus", "late60"]:
        for age in [3, 5]:
            for label, pol in [
                ("delay", Policy(delay=1)),
                ("thin", Policy(participation=0.001)),
                ("slip", Policy(slippage=0.003)),
                ("adverse", Policy(adverse=True)),
            ]:
                test(
                    f"{name}_{age}_{label}",
                    groups[name],
                    w=0.2,
                    late=0.2 if name == "v9plus" else 0.05,
                    age=age,
                    policy=pol,
                )
    for name, w, late in [
        ("balanced", 0.25, 0.2),
        ("growth", 0.3, 0.2),
        ("large", 0.3, 0.25),
    ]:
        plan = groups["v9plus"]
        plan[["ts_code", "dt", "decision"]].to_csv(
            OUT / (name + "_plan.csv"), index=False
        )
        pnl = test(name, plan, w=w, late=late, save=True)
        test(name + "_stress", plan, w=w, late=late, policy=stress, save=True)
        for num in [1, 3, 5]:
            test(
                name + "_omit" + str(num),
                plan,
                w=w,
                late=late,
                omit=set(pnl.nlargest(num).index),
            )
        for start in ["20260101", "20260701"]:
            test(
                name + "_" + start,
                plan,
                w=w,
                late=late,
                account=([d for d in days if d >= start], *env[1:]),
            )
        for tag, policy in [
            ("delay", Policy(delay=1)),
            ("thin", Policy(participation=0.001)),
            ("slip", Policy(slippage=0.003)),
            ("adverse", Policy(adverse=True)),
        ]:
            test(name + "_" + tag, plan, w=w, late=late, policy=policy)
    frame = pd.DataFrame(z).T
    frame.to_csv(OUT / "results.csv")
    report(frame)
    return frame


def report(z):
    from dh.research.multisource import block_delta

    def nav(k):
        return pd.read_csv(OUT / (k + "_nav.csv"), index_col="day").equity

    old = nav("late60__0.2_check")
    original = pd.read_csv(v11.OUT / "late60_nav.csv", index_col="day").equity
    assert old.index.equals(original.index)
    np.testing.assert_allclose(old, original, rtol=0, atol=0.01)
    cohort = pd.read_csv(OUT / "missed.csv")
    trades = pd.read_csv(OUT / "trade_audit.csv")
    feasible = cohort.status.eq("filled")
    lines = [
        "# 猎龙台 V12 · 主升浪与账户收益",
        "",
        "2025-07-01 至 2026-12-25，5 万元纯股票账户。以累计收益 300% 为研究目标，期末净值需达 20 万元。压力场景延迟一分钟、参与率 0.1%、滑点 0.3%。",
        "",
        f"首板收盘后 20 个股票交易记录内最高复权收盘价较首板收盘上涨至少 50% 的事件共 {len(cohort)} 次，涉及 {cohort.ts_code.nunique()} 只股票。同一股票可能重复出现。首板当日 09:35 已封板 {cohort.sealed.sum()} 次，V11 当天买入 {cohort.bought.sum()} 次。停牌日不计入股票交易记录。事后统计仅用于复盘。",
        "",
        f"按09:35观察、09:36起五分钟内限价买一手，预算9900元，满足模拟成交条件的有 {feasible.sum()} 次。其中观察涨幅在2%到4%的有 {(feasible & cohort.gain.between(.02,.04)).sum()} 次。逐票独立模拟，未计入同日资金冲突和信号排序。",
        "",
        f"V11 实际买入且有完整观察期的 {len(trades)} 笔中，有 {trades.potential.ge(.5).sum()} 笔后续最高收盘价较买价高出至少 50%。该价格不代表可实现卖价，盘中实际卖价也可能高于最高收盘价。",
        "",
        "|方案|累计|最大回撤|压力收益|25下|26上|26下|平仓|盈利月|去掉前三笔|去掉前五笔|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, title in [
        ("late60__0.2_check", "V11 10点小仓"),
        ("v9plus__0.2_check", "学习排序及突破各20%"),
        ("balanced", "25%及20%"),
        ("growth", "30%及20%"),
        ("large", "30%及25%"),
        ("v9plus_trailma5_0.5_check", "50%及20%跟踪五日线"),
    ]:
        r = z.loc[k]
        lines.append(
            f"|{title}|{r.ret:.2%}|{r.dd:.2%}|{z.loc[k+'_stress','ret']:.2%}|{r.h1:.2%}|{r.h2:.2%}|{r.h3:.2%}|{r.n:.0f}|{r.positive:.0f}|{z.loc[k+'_omit3','ret']:.2%}|{z.loc[k+'_omit5','ret']:.2%}|"
        )
    lines += [
        "",
        "前三笔和前五笔按各方案盈利金额排序，取消买入后重新回放。三日退出指趋势和补充仓最迟第三个交易日发出卖单，原首板仓另按原有规则。仓位为每次下单预算，实际受资金及整手限制。",
        "",
        "## 其他压力检验",
        "",
        "|方案|延迟一分钟|流动性下降|滑点上升|按分钟高买低卖|2026年初重启|2026年7月重启|与V11收益差中间95%范围|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ["balanced", "growth", "large"]:
        lo, _, hi = block_delta(old, nav(k))
        vals = [
            z.loc[k + "_" + tag, "ret"]
            for tag in ["delay", "thin", "slip", "adverse", "20260101", "20260701"]
        ]
        lines.append(
            "|"
            + k
            + "|"
            + "|".join(f"{v:.2%}" for v in vals)
            + f"|{lo:+.2%} 至 {hi:+.2%}|"
        )
    lines += [
        "",
        "按连续20个交易日配对抽样2000次，未校正多次试验选择偏差。复用历史区间，所有结果为研究回放。",
        "",
        "## 书中选股与持有规则",
        "",
        "深市首板接力组采用第5章条件，并要求开盘及09:35均上涨、成交额至少500万元、股价高于早盘均价。封板延续组参考第6章，前收封板继续持有，未封次晨尝试卖出。",
    ]
    for k in [
        "book_",
        "book_seal",
        "both_seal",
        "momentum_bull_",
        "late60_ma5",
        "v9plus_runnerma5_0.3_check",
    ]:
        r = z.loc[k]
        lines.append(f"- {k} 平仓 {r.n:.0f} 笔，收益 {r.ret:.2%}，回撤 {r.dd:.2%}。")
    (OUT / "主升浪复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
