"""Generate a local summary from the three study outputs."""

import pandas as pd
from dh.research.timing_cache import OUT


def report():
    def read(name):
        return pd.read_csv(OUT / (name + ".csv"))

    a = read("strategy").set_index("strategy")
    t = read("closed_trades")
    t = t[t.strategy == "positive"]
    base = read("split")
    intraday = read("intraday")
    confirmed = read("confirmation")
    placebo = read("placebo")
    per_mille = 0.001 * (t.qty * (t.entry_mid + t.exit_mid * t.factor)).sum()
    lines = [
        "# 首板短线账户复盘",
        "",
        "## 钱亏在哪里",
        "",
        "原账户从 2025-02-06 至 2026-12-25 连续运行，初始 5 万元。以下只拆解已平仓交易，单位为元。正收益筛选组期末无持仓，其他两组另有未平仓市值变化，见 reconcile.csv。",
        "",
        "| 选股方式 | 平仓笔数 | 买入均价到当日收盘 | 收盘到卖出日开盘 | 卖出日开盘到卖出均价 | 滑点与取整 | 税费 | 已平仓损益 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, name in [
        ("rule", "规则前五"),
        ("model", "模型前五"),
        ("positive", "仅预测正收益"),
    ]:
        v = a.loc[k]
        lines.append(
            f"| {name} | {int(v.n)} | "
            + " | ".join(
                f"{v[x]:,.2f}"
                for x in ["intraday", "gap", "morning", "slip", "cost", "net"]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f'正收益筛选组按原交易数量计算，双边千分之一滑点约 {per_mille:,.2f} 元，向不利方向按分取整和涨跌停限价合计另影响 {-a.loc["positive","slip"]-per_mille:,.2f} 元。均为模拟假设，实际平均成交价未必整分。按原成交股数、去掉滑点和税费的价差合计 {t.intraday.sum()+t.gap.sum()+t.morning.sum():,.2f} 元。此处固定成交清单，和免成本后重新分配资金的账户不同。',
            "",
        ]
    )
    for sealed, g in t.groupby("sealed"):
        name = "收盘封板" if sealed else "收盘未封板"
        lines.append(f"- 买入日{name}的 {len(g)} 笔合计 {g.net.sum():,.2f} 元。")
    lines.extend(
        [
            "",
            "收盘是否封板只有收盘后才知道，不能用来筛当天早盘的订单。持有超过一天的交易，隔夜项包含中间日期。",
            "",
            "## 买卖时点复核",
            "",
            "下面每年独立从 5 万元开始。2025 年从 98 种时间与持有组合中按期末权益选取，平仓数须至少 100 笔且不少于同期原方案的 60%。2026 年复核，未用该年给时间组合排名。原模型继续只用月初之前已结算的样本。",
            "",
            "| 年份 | 调整 | 买入窗口起点 | 卖出窗口起点 | 收益 | 最大回撤 | 平均仓位 | 平仓数 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    labels = {
        "base": "原规则",
        "entry": "仅买入",
        "exit": "仅卖出",
        "joint": "买卖一起",
    }

    def hm(v):
        return f"{v//100:02d}:{v%100:02d}"

    for r in base.itertuples():
        lines.append(
            f"| {r.year} | {labels[r.variant]} | {hm(r.entry)} | {hm(r.exit)} | {r.ret:.2%} | {r.dd:.2%} | {r.exposure:.2%} | {r.closed} |"
        )
    lines.extend(
        [
            "",
            "## 盘中确认与随机减单",
            "",
            "原每日前五中，只保留 09:35 收价同时高于昨收和首五分钟均价的信号。09:36 开始买入，下一交易日 09:31 开始卖出。每年随机从同一原始信号列表保留等量信号 300 次，结果用于判断减少交易的影响，不是可交易策略。",
            "",
        ]
    )
    for year, g in placebo.groupby("year"):
        r = confirmed.query("year==@year and group=='confirmed' and not hold").iloc[0]
        lines.append(
            f"- {year} 年确认组 {r.ret:.2%}，随机等量组中位数 {g.ret.median():.2%}，随机组第 5 至 95 百分位 {g.ret.quantile(.05):.2%} 至 {g.ret.quantile(.95):.2%}。"
        )
    lines.extend(
        [
            "",
            "## 重新训练买点模型",
            "",
            "使用所有合格首板，早盘看至 09:35，尾盘看至 14:35。分别按新买点至次日开盘的净收益重训，按月滚动。只选预测为正的前五。续持方案在前一交易日收盘封板时延后退出，持有至多五个交易日再提交卖单，无法成交继续顺延。",
            "",
            "| 本金 | 买入 | 封板续持 | 2026 收益 | 最大回撤 | 平均仓位 | 平仓 | 未平仓 |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in intraday.itertuples():
        lines.append(
            f'| {r.capital:,} | {hm(r.entry)} | {"是" if r.hold else "否"} | {r.ret:.2%} | {r.dd:.2%} | {r.exposure:.2%} | {r.closed} | {r.open_end} |'
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "所有时间表示连续五根分钟线的第一根标签。按五分钟成交额除以成交量估算价格，缺少有效分钟线不撮合，涨停锁死不买、跌停锁死不卖。每日最多五仓，按前一日权益等分，卖出释放的资金和名额当天不复用。平均仓位按每日收盘持仓市值占权益计算。",
            "本次调整未接入动态竞价数据。2026 年数据已在前期研究中查看过，盘中确认和分时重训是探索性实验，不能视为独立盲测。缩减仓位、改变选股和调整卖出都会影响账户收益，不能把变化全部归功于择时。没有为任何策略开启交易。",
        ]
    )
    (OUT / "买卖点与亏损复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    report()
