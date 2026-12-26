"""Rebuild the readable report from execution_study artifacts."""

import pandas as pd
from dh.research.fill_cache import OUT


def report():
    def read(name):
        return pd.read_csv(OUT / (name + ".csv"))

    data = read("summary")
    b = read("bridge")
    f = read("follow")
    v = read("continuous_1_veto_nav")
    orders = read("continuous_1_veto_orders")
    decisions = read("continuous_1_veto_decisions")
    r = data.query(
        "method=='veto' and gate and capital==50000 and period=='continuous'"
    ).iloc[0]
    assert abs(v.equity.iloc[-1] - r.end) < 0.01
    folds = read("folds")
    assert (folds.last_label < folds.month * 100 + 1).all()
    lines = [
        "# 猎龙台跨期复盘",
        "",
        f"连续账户 {v.day.min()} 至 {v.day.max()}，本金 50,000 元，期末 {r.end:,.2f} 元，收益 {r.ret:+.2%}，最大回撤 {r.dd:.2%}。探索性回测，盈利稳定性尚未证实。",
        "",
        "## 原账户的收益差异",
        "",
        "|时期|买入|收盘封板率|封板后次日平均开盘溢价|次日仍封板|候选池封板后次日仍封板|净损益（元）|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for period, g in b.groupby("period"):
        s = f[f.period == period].set_index("scope")
        a = s.loc["fills"]
        lines.append(
            f"|{period}|{a.n}|{a.seal:.2%}|{a.premium:.2%}|{a.continued:.0f}/{a.continue_n:.0f}|{s.loc['pool','continuation']:.2%}|{g.book_pnl.sum():+,.2f}|"
        )
    lines += [
        "",
        "按买入日归类。未平仓按期末收盘计价，连板比较限期内有次日记录的样本。两个时期长度不同。",
        "",
        "|时期|分类|笔数|损益（元）|",
        "|---|---|---:|---:|",
    ]
    for (p, c), g in b.groupby(["period", "class"]):
        lines.append(f"|{p}|{c}|{len(g)}|{g.book_pnl.sum():+,.2f}|")
    lines += [
        "",
        "### 原成交订单在分钟模拟中的去向",
        "",
        "按原交易损益汇总，保留封板续持、关闭情绪过滤。原收益不代表新成交价下的收益。",
        "",
        "|时期|分钟模拟结果|原成交笔数|对应原损益（元）|",
        "|---|---|---:|---:|",
    ]
    reasons = {
        "buy": "成交",
        "partial_buy": "部分成交",
        "sealed_935": "09:35 已封板",
        "unfilled": "限价和容量下未成交",
        "cash_or_lot": "资金不足一手",
    }
    for period, g in b.groupby("period"):
        t = read(f"{period}_0_sealed_orders")
        joined = g.merge(
            t[t.side == "buy"][["day", "code", "status"]],
            on=["day", "code"],
            how="left",
            validate="1:1",
        )
        assert joined.status.notna().all()
        for status, part in joined.groupby("status"):
            lines.append(
                f"|{period}|{reasons.get(status,status)}|{len(part)}|{part.book_pnl.sum():+,.2f}|"
            )
    lines += [
        "",
        "## 固定原买入信号，改用分钟成交",
        "",
        "前两列分别以 5 万元重新起算，连续列跨年保留现金和持仓。收益均已计费，未年化。",
        "",
        "|卖出方案|情绪过滤|2025 下半年|2026 至 12 月 25 日|连续|连续最大回撤|",
        "|---|---|---:|---:|---:|---:|",
    ]
    names = dict(
        next="次日开盘后",
        sealed="封板续持",
        wait="封板次日等到 09:36",
        model="预测非正即卖",
        veto="预测≤−1%才提前卖",
    )
    for (method, gate), g in data[data.capital == 50000].groupby(
        ["method", "gate"], sort=False
    ):
        z = g.set_index("period")
        lines.append(
            f"|{names[method]}|{'开' if gate else '关'}|{z.loc['2025H2','ret']:+.2%}|{z.loc['2026','ret']:+.2%}|{z.loc['continuous','ret']:+.2%}|{z.loc['continuous','dd']:.2%}|"
        )
    lines += [
        "",
        "## 情绪过滤与 −1% 卖出阈值合用",
        "",
        f"共 {r.signals} 个信号，过滤 {r.filtered} 个，买入 {r.buys} 笔，平仓 {r.closed} 笔，胜率 {r.win:.2%}，平均收盘仓位 {r.exposure:.2%}，费用 {r.fees:.2f} 元。封板后模型决策 {len(decisions)} 次，其中缺分 {decisions.score.isna().sum()} 次。",
        "",
        "连续账户按半年分段，以上一段期末权益为基数。",
        "",
    ]
    equity = 50000
    for _, g in v.groupby(v.day // 10000 * 2 + (v.day % 10000 > 630)):
        end = g.equity.iloc[-1]
        lines.append(f"- {g.day.min()} 至 {g.day.max()} 收益 {end/equity-1:+.2%}")
        equity = end
    lines += ["", "盈利贡献最高的三笔已实现损益如下。", ""]
    for (code, day), gain in (
        orders.groupby(["code", "entry"]).pnl.sum().nlargest(3).items()
    ):
        lines.append(f"- {day} 买入 {code}，盈利 {gain:,.2f} 元")
    lines += [
        "",
        "## 敏感性检验",
        "",
        "去掉赢家后从头重跑账户。最不利价格按分钟高点买、低点卖并施加滑点和限价。",
        "",
        "|变化|2025 下半年|2026|连续|",
        "|---|---:|---:|---:|",
    ]
    labels = dict(
        omit1="去掉最大赢家",
        omit3="去掉前三大赢家",
        base="基准",
        minute_late="延后一分钟",
        low_capacity="参与率 0.1%",
        adverse="最不利价格",
        higher_cost="滑点 0.3%",
        combined="延后、低参与率和高滑点",
    )
    for frame, key in [
        (read("fragility"), "case"),
        (read("stress"), "scenario"),
        (data, "capital"),
    ]:
        for k, g in frame.query("gate and method=='veto'").groupby(key):
            name = labels.get(
                k,
                (
                    str(k).replace("cut", "卖出阈值 ")
                    if key != "capital"
                    else f"本金 {k} 元"
                ),
            )
            z = g.set_index("period").ret
            lines.append(
                f"|{name}|{z['2025H2']:+.2%}|{z['2026']:+.2%}|{z['continuous']:+.2%}|"
            )
    p = read("placebo").ret
    assert abs(p.iloc[0] - r.ret) < 1e-8
    lines += [
        "",
        f"将过滤日期循环平移，{len(p)-1} 组错位对照里有 {(p.iloc[1:]>=p.iloc[0]).mean():.2%} 不低于真实过滤结果。错位序列仅用于对照，彼此相关，该比例不是显著性检验的 p 值。",
        "",
        "阈值在查看历史结果后提出。训练按月向前滚动，尚无独立留出期验证整套规则。分钟线无法还原排队、盘口和实际成交。没有接入新增竞价快照。详见 docs/execution.md。",
    ]
    path = OUT / "跨期复盘.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    report()
