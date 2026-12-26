"""Generate research-only tables; annual windows start with independent cash."""

import pandas as pd
from dh.research.four_models import OUT


def report():
    accounts = pd.read_csv(OUT / "accounts.csv")
    old = pd.read_csv(OUT / "2025H2/accounts.csv")
    stress = pd.read_csv(OUT / "stress.csv")
    metrics = pd.read_csv(OUT / "metrics.csv")
    for folder in (OUT, OUT / "2025H2"):
        splits = pd.read_csv(folder / "folds.csv")
        if not (splits.last_label < splits.month * 100 + 1).all():
            raise ValueError("超过可用信息截止日")
        for r in pd.read_csv(folder / "accounts.csv").itertuples():
            name = f"{r.plan}_{r.exit}_{r.capital}"
            nav = pd.read_csv(folder / f"{name}_nav.csv")
            tr = pd.read_csv(folder / f"{name}_orders.csv")
            cash = float(r.capital)
            positions = {}
            for a in tr.itertuples():
                if a.status == "buy":
                    assert a.code not in positions and a.qty % 100 == 0
                    positions[a.code] = a.qty * a.px + a.fee
                    cash -= positions[a.code]
                elif a.status == "sell":
                    assert a.held >= 1
                    cash += positions.pop(a.code) + a.pnl
                else:
                    continue
                assert abs(cash - a.cash) < 0.01 and cash >= 0 and len(positions) <= 5
            assert (
                abs(nav.equity.iloc[-1] - r.final) < 0.01
                and len(positions) == r.open_end
            )
    lines = [
        "# 首板模型复盘",
        "",
        "账户均以 5 万元独立起算。2025 年下半年和 2026 年数据均在此前实验中使用过，后者截至 12 月 25 日。收益未年化，未接入正在下载的历史竞价快照。",
        "",
        "## 四个模型的滚动检验",
        "",
        "| 任务 | 样本数 | 指标 | 模型均方误差 | 历史均值均方误差 |",
        "|---|---:|---:|---:|---:|",
    ]
    names = {
        "seal": "收盘封板",
        "break": "触板后收盘未封",
        "premium": "隔夜溢价",
        "delay": "多持有一天的增量",
    }
    for r in metrics.itertuples():
        score = f"AUC {r.auc:.3f}" if pd.notna(r.auc) else f"秩相关 {r.rank_ic:.3f}"
        lines.append(
            f"| {names[r.target]} | {r.n:,} | {score} | {r.mse:.6f} | {r.reference_mse:.6f} |"
        )
    lines.extend(
        [
            "",
            "AUC 衡量分类排序能力，不是命中率。封板样本含 09:35 已经涨停的股票，部分不可买。炸板标签只在当天触过涨停的样本上定义，不含炸开后回封的股票。回归模型使用整个测试期的秩相关。",
            "",
            "## 同口径账户对比",
            "",
            "| 入场 | 退出 | 2025 下半年 | 2026 收益 | 最大回撤 | 平仓数 | 胜率 | 平均仓位 | 期末持仓数 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    entry = {
        "prior": "原净收益模型",
        "three": "前三模型",
        "combined": "原模型与前三模型交集",
    }
    sell = {"next": "次日卖", "sealed": "封板续持", "dynamic": "模型决定"}
    for r in accounts[accounts.capital == 50000].itertuples():
        h = old[
            (old.capital == 50000) & (old.plan == r.plan) & (old.exit == r.exit)
        ].ret.item()
        lines.append(
            f"| {entry[r.plan]} | {sell[r.exit]} | {h:+.2%} | {r.ret:+.2%} | {r.dd:.2%} | {r.closed} | {r.win:.2%} | {r.avg_exposure:.2%} | {r.open_end} |"
        )
    best = accounts.query(
        "capital==50000 and plan=='combined' and exit=='sealed'"
    ).iloc[0]
    lines.extend(
        [
            "",
            f"交集加封板续持共 {best.signals} 个信号，涨停锁死 {best.blocked} 次，成交 {best.buys} 次。净收益 {best.final-50000:,.2f} 元，盈利前三笔合计 {best.top3:,.2f} 元。",
            "",
            "## 交集策略的成交压力测试",
            "",
            "| 买入假设 | 封板续持 | 仅封板且动态预测为正才续持 |",
            "|---|---:|---:|",
        ]
    )
    cases = {
        "normal": "原五分钟均价加滑点",
        "skip_935_limit": "09:35 已涨停则跳过",
        "no_cap": "模拟买价达到涨停价则不成交",
        "no_touch": "买入窗口内触及涨停即视为未成交",
        "worst": "按窗口最高价再加滑点",
    }
    for k, name in cases.items():
        x = stress[stress["mode"] == k].set_index("exit")
        lines.append(
            f"| {name} | {x.loc['sealed','ret']:+.2%} | {x.loc['gated','ret']:+.2%} |"
        )
    lines.extend(
        [
            "",
            "压力测试仅改变撮合假设，事后知道的窗口最高价不能用来生成订单。限定封板才调用动态卖出是额外探索，未计作原动态模型成绩。",
            "",
            "## 时点与边界",
            "",
            "首板次日 09:35 后，用前一日特征、已知开盘信息和首五分钟行情筛选。封板概率高于当期训练均值、炸板风险低于训练均值、预测隔夜溢价为正，三项同时满足才通过。交集还要求原净收益模型预测为正，按其分数取前五。09:36 至 09:40 模拟买入，当天不能卖出。",
            "原退出规则按下一交易日 09:31 至 09:35 成交均价模拟卖出。动态模型在收盘后比较后两个交易日开盘窗口的复权卖价，预期多持一天有利才续持，训练只含两个窗口均能成交的样本。最多续持至第 5 个交易日提交卖单，锁跌停继续顺延。五个仓位，当日不复用卖出现金。计入双边滑点、向不利方向取整、最低佣金及税费。",
            "",
            "以上为探索性研究，尚未验证真实排队、逐笔成交或独立未来区间。未改变原策略和交易任务。",
        ]
    )
    (OUT / "四模型复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    report()
