"""Compare capacity, trend pullbacks and rotation in one cash account."""

from dataclasses import dataclass, replace
import pandas as pd
import numpy as np
from dh.data.duck import connect, src, DERIVED_DIR
from dh.research import book_study as book, portfolio as pf, early_flow
from dh.sim.minute_fills import Policy, replay

OUT = DERIVED_DIR / "active_v8"


def features():
    x = pd.read_parquet(
        book.DATA,
        columns=[
            "ts_code",
            "dt",
            "prev",
            "sector",
            "cash5",
            "gain",
            "gap",
            "circ_mv",
            "change5",
            "change10",
            "sealed",
            "trend",
            "px",
            "ma10",
            "ma20",
            "pct_chg",
            "nup",
            "pre_close",
        ],
    )
    return from_snapshot(x)


def from_snapshot(x):
    x=x.copy()
    # Same-day industry ranks stop at 09:35. Prior-day trend uses only completed bars.
    x["cashrank"] = x.cash5.groupby(x.dt).rank(pct=True)
    x["strong"] = x.gain.gt(0.02)
    x["large"] = x.cashrank.gt(0.97)
    sec = (
        x.groupby(["dt", "sector"])
        .agg(
            money=("cash5", "sum"),
            active=("large", "sum"),
            boards=("sealed", "sum"),
            rise=("gain", "mean"),
            leaders=("strong", "mean"),
            n=("gain", "size"),
        )
        .reset_index()
    )
    sec = sec[sec.n >= 8].copy()
    sec["heat"] = (
        sec.groupby("dt")[["money", "active", "boards", "rise", "leaders"]]
        .rank(pct=True)
        .mean(axis=1)
    )
    sec["heat"] = sec.heat.groupby(sec.dt).rank(pct=True)
    x = x.merge(sec[["dt", "sector", "heat"]], on=["dt", "sector"], validate="m:1")
    x["distance"] = x.px / x.ma10 - 1
    x["momentum"] = x.change10.groupby(x.dt).rank(pct=True)
    x["size"] = x.circ_mv.groupby(x.dt).rank(pct=True)
    x["bounce"] = x.gain - x.gap
    x["relative"] = x.gain - x.groupby(["dt", "sector"]).gain.transform("mean")
    x["leader"] = x[["heat", "cashrank", "momentum", "size"]].mean(axis=1)
    return x[
        (~x.sealed)
        & (x.cash5 >= 5e6)
        & (x.px > x.ma20)
        & (x.ma10 > x.ma20)
        & (x.change10 > 0)
    ].copy()


def select(x, style="retest", heat=0.8, bounce=0.01, band=0.025):
    mask = x.heat.ge(heat) & x.gain.between(-0.03, 0.04)
    if style == "retest":
        mask &= x.distance.abs().le(band) & (x.nup >= 1) & (x.pct_chg < 0)
    elif style == "core":
        mask &= (x.size >= 0.7) & x.distance.abs().le(band) & (x.bounce > 0)
    elif style == "dip":
        mask &= (
            x.gap.lt(-0.01) & (x.cashrank > 0.7) & (x.bounce > 0) & (x.change5 < 0.08)
        )
    elif style == "surge":
        mask &= x.trend & (x.bounce >= bounce) & (x.change5 < 0.08) & (x.relative > 0)
    else:
        raise ValueError(style)
    return (
        x.loc[mask]
        .sort_values(["dt", "leader", "ts_code"], ascending=[True, False, True])
        .drop_duplicates("dt")
    )


@dataclass
class Allocation(pf.Overlay):
    extra: frozenset = frozenset()
    budget: float = 0.15
    moving: dict = None

    def weight(self, code, d, dd):
        if (d, code) in self.extra:
            return self.budget
        return super().weight(code, d, dd)


def simulate(
    env,
    base,
    o,
    signals,
    *,
    policy=Policy(),
    max_age=5,
    capital=50000,
    omit=(),
    save=None,
    output_dir=OUT,
    cache_horizon=45,
    entry_times=None,
    exit_override=None,
    independent=frozenset(),
    ledger=None,
):
    days, m, p, risk, forecasts = env
    picks = {d: list(cs) for d, cs in base.items()}
    extra = set()
    for row in signals.itertuples():
        if row.ts_code in picks.get(row.dt, []):
            continue
        picks.setdefault(row.dt, []).append(row.ts_code)
        extra.add((row.dt, row.ts_code))
    if omit:
        picks = {d: [c for c in cs if (d, c) not in omit] for d, cs in picks.items()}

    def exit_clock(code, d, age, pos, b, path, sealed):
        if exit_override is not None:
            override = exit_override(code, d, age, pos, b, path, sealed)
            if override is not None:
                return override
        if (pos["entry"], code) not in extra:
            return None
        if age >= max_age:
            return 31
        if sealed:
            return 0
        prev = m.get((code, days[day_idx[d] - 1]))
        if prev and (
            prev.close * prev.adj * pos["qty"] / pos["adj"] <= pos["cost"] * 0.97
            or prev.close * prev.adj * pos["qty"] / pos["adj"] >= pos["cost"] * 1.15
        ):
            return 31
        if age >= 2 and code in o.moving.get(d, ()):
            return 31
        return 0

    day_idx = {d: i for i, d in enumerate(days)}
    nav, orders = replay(
        days,
        m,
        p,
        picks,
        risk,
        forecasts,
        policy,
        "veto",
        True,
        capital,
        overlay=replace(o, extra=frozenset(extra)),
        exit_clock=exit_clock,
        independent=independent,
        cache_horizon=cache_horizon,
        entry_times=entry_times,
    )
    v = pd.DataFrame(nav)
    t = pd.DataFrame(orders)
    for field in ("side", "status", "entry", "code", "fee", "pnl"):
        if field not in t:
            t[field] = np.nan
    t["source"] = [
        (
            "fund"
            if r.code in o.funds
            else "extra" if (r.entry, r.code) in extra else "base"
        )
        for r in t.itertuples()
    ]
    if ledger is not None:
        ledger(v,t)
    if save:
        v.to_csv(output_dir / (save + "_nav.csv"), index=False)
        t.to_csv(output_dir / (save + "_orders.csv"), index=False)
    sales = t[t.side == "sell"]
    unrealized = v.equity.iloc[-1] - capital - sales.pnl.sum()
    stock = sales[sales.source != "fund"]
    closed = stock[stock.status == "sell"]
    pnl = (
        stock.groupby(["entry", "code"])
        .pnl.sum()
        .reindex(closed.set_index(["entry", "code"]).index)
    )
    h = v.groupby(
        v.day.str[:4] + (v.day.str[4:6] > "06").astype(int).astype(str)
    ).equity.last()
    h = h / h.shift(fill_value=capital) - 1
    months = v.groupby(v.day.str[:6]).equity.last()
    active = v.equity - v.cash - v.fund_value
    return (
        dict(
            unrealized=unrealized,
            ret=v.equity.iloc[-1] / capital - 1,
            dd=v.dd.min(),
            exposure=(1 - v.cash / v.equity).mean(),
            stocks=(active / v.equity).mean(),
            stock_days=(active > 0.01).sum(),
            n=len(closed),
            added=closed.source.eq("extra").sum(),
            win=(pnl > 0).mean(),
            base=sales.loc[sales.source == "base", "pnl"].sum(),
            extra=sales.loc[sales.source == "extra", "pnl"].sum(),
            etf=sales.loc[sales.source == "fund", "pnl"].sum(),
            fees=t.fee.sum(),
            open_end=v.positions.iloc[-1],
            stale=v.stale.sum(),
            positive=(months > months.shift(fill_value=capital)).sum(),
            h1=h.iloc[0],
            h2=h.iloc[1] if len(h) > 1 else np.nan,
            h3=h.iloc[-1],
        ),
        pnl,
    )


def setup():
    OUT.mkdir(exist_ok=True)
    env, base, b, close = pf.prepare()
    book.universe()
    x = features()
    assert (x.prev < x.dt).all()
    plans = {k: select(x, k) for k in ["retest", "core", "dip", "surge"]}
    plans["old"] = x.head(0)
    early_flow.extend(env, list(plans.values()))
    return (
        env,
        base,
        Allocation(
            b.roles,
            b.breadth,
            pf.rotation(close, env[0], stop=60),
            True,
            True,
            True,
            moving=stops(),
        ),
        plans,
        x,
        close,
    )


def stops():
    with connect(3) as c:
        z = c.execute(
            f"""with x as (select ts_code,trade_date,close*adj_factor as price,
         avg(close*adj_factor) over(partition by ts_code order by trade_date rows between 4 preceding and current row) as avg5
         from {src('daily')} d join {src('adj_factor')} a using(ts_code,trade_date)
         where trade_date>='20250601' and (ts_code like '60%.SH' or ts_code like '00%.SZ'))
         select trade_date,ts_code from x where price<avg5"""
        ).fetch_df()
    days = pf.calendar()
    nxt = dict(zip(days, days[1:]))
    return {nxt[d]: set(g.ts_code) for d, g in z.groupby("trade_date") if d in nxt}


def regimes():
    with connect(3) as c:
        x = (
            c.execute(
                f"""select trade_date,close from {src('index_daily')} where ts_code='000001.SH'
            and trade_date >= '20240101' order by 1"""
            )
            .fetch_df()
            .set_index("trade_date")
            .close
        )
    return trend_flags(x)


def trend_flags(x):
    dif = x.ewm(span=12, adjust=False).mean() - x.ewm(span=26, adjust=False).mean()
    ma20 = x.rolling(20).mean()
    ma60 = x.rolling(60).mean()
    flags = pd.DataFrame(
        dict(
            macd=dif > dif.ewm(span=9, adjust=False).mean(),
            bull=(x > ma20) & (ma20 > ma60),
            rising=(x > ma60) & (ma60 > ma60.shift(5)),
            momentum=(x.pct_change(20) > 0) & (x.pct_change(60) > 0),
        )
    )
    flags["confirm"] = flags.bull & flags.macd
    return flags


def gate(plan, flags, mode="confirm"):
    if not (plan.prev < plan.dt).all():
        raise ValueError("prior trading date required")
    return plan[plan.prev.isin(flags.index[flags[mode]])]


def run():
    env, base, o, plans, x, close = setup()
    flags = regimes()
    q = gate(plans["surge"], flags)
    old = plans["old"]
    rows = {}

    def test(
        name, plan=q, w=0.6, budget=0.15, stop=60, skip=None, data=env, save=False, **kw
    ):
        targets = pf.rotation(close, env[0], stop=stop) if w else {}
        if skip:
            targets = {d: t if t != skip else None for d, t in targets.items()}
        a = replace(o, targets=targets, budget=budget, fund_weight=w)
        rows[name], pnl = simulate(
            data, base, a, plan, save=name if save else None, **kw
        )
        return pnl

    test("baseline", old, 0.4, save=True)
    ref = pd.read_csv(pf.OUT / "ma60_nav.csv", dtype={"day": str})
    check = pd.read_csv(OUT / "baseline_nav.csv", dtype={"day": str})
    assert ref.day.equals(check.day)
    np.testing.assert_allclose(ref.equity, check.equity, rtol=0, atol=0.01)
    test("active40", w=0.4, save=True)
    test("size60", old, save=True)
    pnl = test("active60", save=True)
    test("stocks_old", old, 0)
    test("stocks_new", w=0)
    for name, plan in plans.items():
        if name == "old":
            continue
        test(name + "_all", plan)
        for mode in flags:
            test(name + "_" + mode, gate(plan, flags, mode))
    for w in [0.5, 0.55, 0.65, 0.7]:
        test(f"weight{w}", w=w)
        test(f"control{w}", old, w)
    for budget in [0.10, 0.125, 0.175, 0.19, 0.20, 0.21, 0.225]:
        trades = test(f"budget{budget}", budget=budget, save=budget == 0.20)
        if budget == 0.20:
            for k in [1, 3, 5]:
                test(f"large_omit{k}", budget=0.2, omit=set(trades.nlargest(k).index))
    test("large40", w=0.4, budget=0.2, save=True)
    test("large_stocks", w=0, budget=0.2)
    test("large_no_filter", plans["surge"], budget=0.2)
    test("large_without_growth", skip="159915.SZ", budget=0.2)
    for days in [3, 4, 6, 7, 10]:
        test(f"age{days}", max_age=days)
    for stop in [40, 50, 70, 80]:
        test(f"ma{stop}", stop=stop)
    for k in [1, 3, 5]:
        test(f"omit{k}", omit=set(pnl.nlargest(k).index))
    for code in o.funds:
        test("without_" + code, skip=code)
    for name, policy in dict(
        delay=Policy(delay=1),
        thin=Policy(participation=0.001),
        slip=Policy(slippage=0.003),
        harsh=Policy(delay=1, participation=0.001, slippage=0.003),
    ).items():
        test(name, policy=policy)
        test(name + "_large", budget=0.20, policy=policy)
        test(name + "_control", old, 0.4, policy=policy)
    for start in ["20260101", "20260701"]:
        data = ([d for d in env[0] if d >= start], *env[1:])
        test("restart" + start, data=data)
        test("restart_control" + start, old, 0.4, data=data)
    neighbors = {
        f"grid_{h}_{b}": gate(select(x, "surge", h, b), flags)
        for h in [0.75, 0.8, 0.85]
        for b in [0.008, 0.01, 0.012]
    }
    early_flow.extend(env, list(neighbors.values()))
    for name, plan in neighbors.items():
        test(name, plan)
        test("large_" + name, plan, budget=0.2)
        test("same_" + name, plan, 0.4)
    z = pd.DataFrame(rows).T
    z.to_csv(OUT / "summary.csv")
    q.to_csv(OUT / "signals.csv", index=False)
    report(z)
    return z


def report(z):
    lines = [
        "# 猎龙台 · 资金利用率复盘",
        "",
        "2025-07-01 至 2026-12-25，5 万元起步，日末持仓市值占净值的平均值衡量仓位。收益含费用和期末持仓市值。股票按完整平仓计数，分批合并。半年度列按连续净值切分。",
        "",
        "|方案|累计|最大回撤|平均仓位|平均股票仓位|持股天数|股票平仓|股票胜率|盈利月|25下|26上|26下|",
        "|---|" + "---:|" * 11,
    ]
    for key, title in [
        ("baseline", "原版"),
        ("active40", "短线15% ETF40%"),
        ("large40", "短线20% ETF40%"),
        ("large_stocks", "短线20% 纯股票"),
        ("large_no_filter", "短线20% ETF60% 无指数过滤"),
        ("size60", "只提ETF预算"),
        ("active60", "联合方案"),
        ("budget0.2", "短线预算20%"),
        ("surge_all", "联合去掉指数过滤"),
        ("stocks_old", "原股票"),
        ("stocks_new", "新股票"),
    ]:
        r = z.loc[key]
        lines.append(
            f"|{title}|{r.ret:.2%}|{r.dd:.2%}|{r.exposure:.2%}|{r.stocks:.2%}|{r.stock_days:.0f}|{r.n:.0f}|{r.win:.2%}|{r.positive:.0f}|{r.h1:.2%}|{r.h2:.2%}|{r.h3:.2%}|"
        )
    lines += [
        "",
        "## 平仓归因（元）",
        "",
        "|方案|原股票|新增股票|ETF|新增平仓|总费用（已扣）|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in ["baseline", "active40", "large40", "size60", "active60", "budget0.2"]:
        r = z.loc[key]
        assert r.open_end == 0 and abs(r.unrealized) < 0.01
        lines.append(
            f"|{key}|{r.base:.2f}|{r.extra:.2f}|{r.etf:.2f}|{r.added:.0f}|{r.fees:.2f}|"
        )
    lines += [
        "",
        "## 参数与成交压力",
        "",
        "行业热度分位门槛 75%、80%、85% 与开盘后涨幅增量 0.8、1、1.2 个百分点交叉，共 9 组。",
    ]
    for key, title in [
        ("same_grid", "ETF 40%"),
        ("grid", "ETF 60%"),
        ("large_grid", "ETF 60% 且短线 20%"),
    ]:
        a = z.loc[z.index.str.startswith(key), "ret"]
        lines.append(
            f"- {title}，最低 {a.min():.2%}，中位 {a.median():.2%}，最高 {a.max():.2%}。"
        )
    lines += [
        "",
        "## 完整试验记录",
        "",
        "无指数过滤仍保留原情绪否决。omit 按对应方案事后盈利最大的股票交易逐笔屏蔽再回放。without 屏蔽指定 ETF 的全部目标日，不递补。restart 从该日重新投入 5 万。各项为同一段历史上的探索，存在选优偏差。",
        "",
        "|试验|收益|回撤|股票平仓|新增股票已实现损益|期末浮盈亏|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, r in z.iterrows():
        lines.append(
            f"|{key}|{r.ret:.2%}|{r.dd:.2%}|{r.n:.0f}|{r.extra:.2f}|{r.unrealized:.2f}|"
        )
    (OUT / "资金利用率复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    print(run().iloc[:6].round(4).T)
