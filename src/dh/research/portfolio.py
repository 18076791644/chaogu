"""Shared-cash first-board and ETF rotation experiment, using only local caches."""

from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from dh.data.duck import connect, src, DERIVED_DIR
from dh.research.execution_study import load
from dh.research.sell_open import calendar, sentiment
from dh.research.fill_cache import OUT as OLD
from dh.sim.minute_fills import Policy, replay
from dh.sim.account import Bar

OUT = DERIVED_DIR / "portfolio_v4"
PREV = DERIVED_DIR / "selection_v3"
FUNDS = ("510300.SH", "510500.SH", "159915.SZ", "518880.SH")


def leaders(u, days):
    u = u.dropna(subset=["industry"]).copy()
    u["decision"] = u.trade_date.map(dict(zip(days, days[1:])))
    u["pressure"] = u.fd_amount / u.float_mv.replace(0, np.nan)
    u = u.sort_values(
        ["limit_times", "first_time", "pressure", "ts_code"],
        ascending=[False, True, False, True],
    )
    group = u.groupby(["trade_date", "industry"])
    u["rank_in_sector"] = group.cumcount() + 1
    u["peers"] = group.ts_code.transform("size")
    u["role"] = np.select(
        [u.peers.eq(1), u.rank_in_sector.eq(1)], ["solo", "leader"], default="follower"
    )
    return u


def rotation(close, days, fast=20, slow=60, stop=None):
    # Re-evaluate on the first session of each month using yesterday's adjusted prices.
    a = close.pct_change(fast, fill_method=None)
    b = close.pct_change(slow, fill_method=None)
    score = ((a + b) / 2).where((a > 0) & (b > 0)).shift(1)
    if stop:
        below = close.shift(1) < close.rolling(stop).mean().shift(1)
    targets = {}
    last = None
    for d in days:
        if d[:6] != last:
            row = score.loc[d].dropna()
            target = row.idxmax() if len(row) else None
            last = d[:6]
        if stop and target and below.loc[d, target]:
            target = None
        targets[d] = target
    return targets


@dataclass
class Overlay:
    roles: dict
    breadth: dict
    targets: dict
    dynamic: bool = False
    tilt: bool = False
    trim: bool = False
    fund_weight: float = 0.4
    funds: tuple = FUNDS

    def weight(self, code, d, dd):
        if code in self.funds:
            return self.fund_weight
        w = 0.2
        if self.dynamic:
            w = 0.3 if self.breadth[d] >= 0.5 else 0.2
            if dd <= -0.05:
                w *= 0.5
        if self.tilt:
            w *= dict(leader=1.25, follower=0.75).get(self.roles.get((code, d)), 1.0)
        return min(0.35, w)


def prepare(picks=None, preds=None):
    OUT.mkdir(exist_ok=True)
    cal = calendar()
    days = [d for d in cal if d >= "20250701"]
    reg = sentiment(cal)
    archived = picks is None
    if archived:
        market, minutes, _ = load(cal)
        t = pd.read_csv(PREV / "gain7_orders.csv", dtype={"day": str})
        picks = t[t.side == "buy"].groupby("day").code.apply(list).to_dict()
    else:
        from dh.research.execution_study import market_data
        from dh.research.selection import OUT as selection_dir
        market, minutes, _ = market_data(cal, picks, selection_dir / "minutes.parquet")
    if preds is None:
        z = pd.read_parquet(OLD / "exit.parquet").dropna(subset=["score"])
        preds = {(r.ts_code, r.decision): r.score for r in z.itertuples()}
    with connect(3) as c:
        u = c.execute(
            f"""select trade_date,ts_code,industry,limit_times,first_time,fd_amount,float_mv
            from {src('limit_list_d')} where "limit"='U' and trade_date between '20250205' and '20261225'"""
        ).fetch_df()
        funds = c.execute(
            f"""select ts_code,trade_date,d.close,d.pre_close,a.adj_factor from {src('fund_daily')} d
           join {src('fund_adj')} a using(ts_code,trade_date) where ts_code in {FUNDS} and trade_date between '20250205' and '20261225'"""
        ).fetch_df()
        bars = c.execute(
            f"""select ts_code,replace(substr(trade_time,1,10),'-','') as day,cast(substr(trade_time,15,2) as int) as minute_no,close,high,low,amount,vol
         from {src('etf_mins')} where ts_code in {FUNDS} and freq='1min' and trade_time>='2025-07-01' and trade_time<'2026-12-26'
         and substr(trade_time,12,5) between '09:31' and '09:41'"""
        ).fetch_df()
    assert not bars.duplicated(["ts_code", "day", "minute_no"]).any()
    assert len(bars) == len(days) * len(FUNDS) * 11
    for r in bars.itertuples():
        minutes.setdefault((r.ts_code, r.day), {})[r.minute_no] = r
    for r in funds.itertuples():
        # Conservative 9.8% price band for simulated orders, not exchange limit metadata.
        market[r.ts_code, r.trade_date] = Bar(
            r.close, r.adj_factor, r.pre_close * 1.098, r.pre_close * 0.902, 0, 0, 0, 0
        )
    funds["adjusted"] = funds.close * funds.adj_factor
    close = funds.pivot(
        index="trade_date", columns="ts_code", values="adjusted"
    ).reindex(index=cal, columns=FUNDS)
    assert close.notna().all().all()
    board = leaders(u, cal)
    assert not board.duplicated(["ts_code", "trade_date"]).any()
    board = board[board.decision.isin(days)]
    if archived:
        board.to_csv(OUT / "sectors.csv", index=False)
    roles = {(r.ts_code, r.decision): r.role for r in board.itertuples()}
    base = Overlay(roles, dict(zip(reg.decision, reg.breadth)), {})
    return (
        (days, market, minutes, dict(zip(reg.decision, reg.risk)), preds),
        picks,
        base,
        close,
    )


def simulate(
    env,
    picks,
    overlay,
    policy=Policy(),
    capital=50000,
    save=None,
    omit=0,
    all_assets=False,
):
    days, market, minutes, risk, preds = env
    v, t = replay(
        days,
        market,
        minutes,
        picks,
        risk,
        preds,
        policy,
        "veto",
        True,
        capital,
        overlay=overlay,
    )
    v = pd.DataFrame(v)
    t = pd.DataFrame(t)
    t["fund"] = t.code.isin(FUNDS)
    t["role"] = [
        overlay.roles.get((r.code, r.entry), "unknown") if not r.fund else "ETF"
        for r in t.itertuples()
    ]
    sales = t[t.side == "sell"]
    realized = sales.groupby(["entry", "code"]).pnl.sum(min_count=1).dropna()
    if omit:
        pool = (
            realized
            if all_assets
            else realized[~realized.index.get_level_values("code").isin(FUNDS)]
        )
        drop = set(pool.nlargest(omit).index)
        plan = {d: [c for c in cs if (d, c) not in drop] for d, cs in picks.items()}
        # Remove the entire uninterrupted target interval of each omitted ETF trade.
        targets = overlay.targets.copy()
        for entry, c in drop:
            if c in FUNDS:
                for day in days[days.index(entry) :]:
                    if targets[day] != c:
                        break
                    targets[day] = None
        return simulate(env, plan, replace(overlay, targets=targets), policy, capital)
    if save:
        v.to_csv(OUT / (save + "_nav.csv"), index=False)
        t.to_csv(OUT / (save + "_orders.csv"), index=False)
    half = v.groupby(
        v.day.str[:4] + (v.day.str[4:6] > "06").astype(int).astype(str)
    ).equity.last()
    h = half / half.shift(fill_value=capital) - 1
    months = v.groupby(v.day.str[:6]).equity.last()
    stocks = sales[~sales.fund]
    return dict(
        ret=v.equity.iloc[-1] / capital - 1,
        dd=v.dd.min(),
        h1=h.iloc[0],
        h2=h.iloc[1],
        h3=h.iloc[2],
        exposure=(1 - v.cash / v.equity).mean(),
        etf=(v.fund_value / v.equity).mean(),
        closed=(stocks.status == "sell").sum(),
        trims=(stocks.trim.eq(True) & stocks.pnl.notna()).sum(),
        fees=t.fee.sum(),
        stock_realized=stocks.pnl.sum(),
        open_end=v.positions.iloc[-1],
        stale=v.stale.sum(),
        positive=(months > months.shift(fill_value=capital)).sum(),
        worst=(months / months.shift(fill_value=capital) - 1).min(),
        end=v.equity.iloc[-1],
    )


def run():
    env, picks, b, close = prepare()
    days = env[0]
    target = rotation(close, days)
    pd.DataFrame(list(target.items()), columns=["day", "target"]).to_csv(
        OUT / "rotation.csv", index=False
    )
    full = replace(b, dynamic=True, tilt=True, trim=True, targets=target)
    configs = {
        "old": b,
        "leader": replace(b, tilt=True),
        "dynamic": replace(b, dynamic=True),
        "trim": replace(b, trim=True),
        "stock": replace(full, targets={}),
        "rotation": replace(b, targets=target),
        "full": full,
        "no_trim": replace(full, trim=False),
        "no_tilt": replace(full, tilt=False),
        "no_dynamic": replace(full, dynamic=False),
        "passive": replace(full, targets=dict.fromkeys(days, FUNDS[0])),
    }
    for period in (10, 20, 40, 60):
        configs["ma" + str(period)] = replace(
            full, targets=rotation(close, days, stop=period)
        )
    configs["half_etf"] = replace(full, fund_weight=0.2)
    rows = []
    for name, o in configs.items():
        a = simulate(env, picks, o, save=name)
        if name == "old":
            assert np.allclose(
                pd.read_csv(OUT / "old_nav.csv").equity,
                pd.read_csv(PREV / "gain7_nav.csv").equity,
                rtol=0,
                atol=0.005,
            )
        for k in (1, 3):
            a["omit" + str(k)] = simulate(env, picks, o, omit=k)["ret"]
        for k in (1, 3):
            a["all_omit" + str(k)] = simulate(env, picks, o, omit=k, all_assets=True)[
                "ret"
            ]
        rows.append(dict(plan=name, **a))
    rows.append(dict(plan="etf_only", **simulate(env, {}, full, save="etf_only")))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    trials = []
    for name in ("old", "full", "ma20", "ma40", "ma60"):
        o = configs[name]
        for scenario, pol, cap in [
            ("base", Policy(), 50000),
            ("adverse", Policy(adverse=True), 50000),
            ("delay", Policy(delay=1), 50000),
            ("slip", Policy(slippage=0.003), 50000),
            ("thin", Policy(participation=0.001), 50000),
            ("combined", Policy(0.001, 1, 0.003), 50000),
            ("10k", Policy(), 10000),
            ("20k", Policy(), 20000),
            ("100k", Policy(), 100000),
        ]:
            trials.append(
                dict(plan=name, scenario=scenario, **simulate(env, picks, o, pol, cap))
            )
        for half, dates in enumerate(
            [
                days[:],
                [d for d in days if d >= "20260101"],
                [d for d in days if d >= "20260701"],
            ]
        ):
            if half == 0:
                continue
            # Restart flat at a month boundary with a new 50k account and the same known signals.
            nav, _ = replay(
                dates,
                env[1],
                env[2],
                picks,
                env[3],
                env[4],
                Policy(),
                "veto",
                True,
                overlay=o,
            )
            trials.append(
                dict(
                    plan=name,
                    scenario=["", "restart26", "restart26H2"][half],
                    ret=nav[-1]["equity"] / 50000 - 1,
                )
            )
    stress = pd.DataFrame(trials)
    stress.to_csv(OUT / "stress.csv", index=False)
    print(stress.pivot(index="scenario", columns="plan", values="ret").round(4))
    rolling = []
    months = sorted(set(d[:6] for d in days))
    for start, end in zip(months, months[5:]):
        dates = [d for d in days if start <= d[:6] <= end]
        for name in ("old", "full", "ma20", "ma40", "ma60"):
            nav, _ = replay(
                dates,
                env[1],
                env[2],
                picks,
                env[3],
                env[4],
                Policy(),
                "veto",
                True,
                overlay=configs[name],
            )
            rolling.append(
                dict(
                    start=dates[0],
                    end=dates[-1],
                    plan=name,
                    ret=nav[-1]["equity"] / 50000 - 1,
                    dd=min(v["dd"] for v in nav),
                )
            )
    windows = pd.DataFrame(rolling)
    windows.to_csv(OUT / "rolling.csv", index=False)
    report(df.set_index("plan"), stress, windows)


def report(df, stress, windows):
    names = dict(
        old="上一版",
        leader="只加龙头权重",
        dynamic="只加动态仓位",
        trim="只加分批止盈",
        stock="股票三项合用",
        rotation="上一版加轮动",
        full="四项合用",
        no_trim="组合去分批",
        no_tilt="组合去龙头",
        no_dynamic="组合去动态仓位",
        passive="股票三项加沪深300 ETF 固定持有",
        half_etf="ETF 初始权重降至 20%",
        etf_only="仅轮动，初始权重 40%",
    )
    lines = [
        "# 双策略共用现金账户",
        "",
        "2025-07-01 至 2026-12-25，初始 50,000 元。累计收益扣除模拟费用，未年化。各半年沿用前期权益和持仓。资金利用率按每日收盘持仓市值占权益比例取平均。",
        "",
        "## 模块对照与趋势退出",
        "",
        "|方案|累计|最大回撤|平均仓位|2025 下半年|2026 上半年|2026 下半年|去前三赢家|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in df.iterrows():
        omit = f"{r.all_omit3:+.2%}" if pd.notna(r.all_omit3) else "—"
        lines.append(
            f"|{names.get(name,name[2:]+' 日均线退出')}|{r.ret:+.2%}|{r.dd:.2%}|{r.exposure:.2%}|{r.h1:+.2%}|{r.h2:+.2%}|{r.h3:+.2%}|{omit}|"
        )
    lines += [
        "",
        "去前三赢家按股票与 ETF 合并后的已实现损益排名，剔除股票信号或对应 ETF 持有区间后重跑。均线退出在观察组合亏损后提出，样本内比较存在选择偏差。",
        "",
        "## 60 日方案的盈利来源",
        "",
    ]
    r = df.loc["ma60"]
    t = pd.read_csv(OUT / "ma60_orders.csv")
    sales = (
        t[t.side == "sell"]
        .groupby(["entry", "code", "role"])
        .pnl.sum(min_count=1)
        .dropna()
        .sort_values(ascending=False)
    )
    v = pd.read_csv(OUT / "ma60_nav.csv")
    assert r.open_end == 0 and abs(sales.sum() + 50000 - r.end) < 0.01
    lines += [
        f"期末 {r.end:,.2f} 元，费用 {r.fees:.2f} 元，盈利月份 {r.positive:.0f}/18。最大单笔占净利润 {sales.iloc[0]/sales.sum():.1%}，前三笔占 {sales.head(3).sum()/sales.sum():.1%}。去最大一笔重跑收益 {r.all_omit1:+.2%}。",
        "",
        "|入场身份|完整交易数|净损益（元）|",
        "|---|---:|---:|",
    ]
    for key, g in sales.groupby(level="role"):
        label = {
            "solo": "行业仅一只涨停",
            "leader": "行业领涨",
            "follower": "行业跟随",
            "unknown": "匹配缺失",
        }.get(key, key)
        lines.append(f"|{label}|{len(g)}|{g.sum():+,.2f}|")
    lines += [
        "",
        "前一日同行业涨停股按连板数、首次封板时间、封单相对流通市值排序。行业只有一只涨停时使用中性权重。该分类不能识别所有跨行业题材。",
        "",
        f"分批止盈实际触发 {r.trims:.0f} 次。无均线退出时，分批组相对不分批组收益差为 {(df.loc['full','ret']-df.loc['no_trim','ret'])*100:+.2f} 个百分点。",
        "",
        "## 成本与起始时间",
        "",
        "|假设|上一版|四项合用|20 日|40 日|60 日|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = dict(
        base="原条件",
        delay="延后一分钟",
        adverse="分钟最高买最低卖",
        slip="单边滑点 0.3%",
        thin="成交参与率 0.1%",
        combined="延后、高滑点、低参与率",
        restart26="2026 年初空仓启动",
        restart26H2="2026 下半年空仓启动",
    )
    for key, g in stress.groupby("scenario", sort=False):
        q = g.set_index("plan").ret
        lines.append(
            f"|{labels.get(key,key+' 本金')}|"
            + "|".join(f"{q[k]:+.2%}" for k in ["old", "full", "ma20", "ma40", "ma60"])
            + "|"
        )
    lines += [
        "",
        "## 每月空仓启动，持有六个自然月",
        "",
        "窗口相互重叠，末月截至 12 月 25 日。未平仓按收盘计价。各窗口共享同一批历史数据，不能视为独立检验。",
        "",
        "|起止日期|上一版|四项合用|20 日|40 日|60 日|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (a, b), g in windows.groupby(["start", "end"]):
        q = g.set_index("plan").ret
        lines.append(
            f"|{a} 至 {b}|"
            + "|".join(f"{q[k]:+.2%}" for k in ["old", "full", "ma20", "ma40", "ma60"])
            + "|"
        )
    lines += [
        "",
        "## 60 日方案逐月净值",
        "",
        "|月份|月末权益（元）|月收益|平均仓位|",
        "|---|---:|---:|---:|",
    ]
    start = 50000
    for month, g in v.groupby(v.day // 100):
        end = g.equity.iloc[-1]
        lines.append(
            f"|{month}|{end:,.2f}|{end/start-1:+.2%}|{(1-g.cash/g.equity).mean():.2%}|"
        )
        start = end
    lines += [
        "",
        "本轮没有独立留出期。ETF 交易笔数很少，分钟成交、复权和交易费用皆为近似。没有接入新增竞价快照。完整假设见 docs/portfolio.md。",
    ]
    (OUT / "组合复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
