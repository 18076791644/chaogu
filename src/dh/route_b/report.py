"""Export only aggregate, reviewable experiment metrics."""

from pathlib import Path
import sys, hashlib
import pandas as pd


def publish(out, docs):
    x = pd.read_csv(out / "results.csv")
    x = x.sort_values(["timing", "source", "case", "step"])
    x["change_yuan"] = x.groupby(["source", "case", "timing"]).ret.diff() * 50000
    x.to_csv(docs / "route-b-results.csv", index=False, lineterminator="\n")
    (docs / "route-b-reconcile.csv").write_bytes(
        (out / "reconcile.csv").read_bytes().replace(b"\r\n", b"\n")
    )
    lines = [
        "# Route B 账户明细",
        "",
        "腿列依次是买入尝试、实际成交、含费净损益（元）。增量是同口径相邻两步的账户权益差。捕获为首板收盘已持有且随后连续封到第三板的事件数 / 全部这类事件数。",
        "",
    ]
    for timing, title in [
        ("after", "主表 · 先排名后否决"),
        ("before", "对照 · 先排雷再排名"),
    ]:
        lines += [
            "## " + title,
            "",
            "闸门|情景|Step|净收益|增量元|最大回撤|成交|捕获|腿 1|腿 2|腿 3",
            "---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:",
        ]
        for r in x[x.timing == timing].itertuples():
            legs = "|".join(
                f"{getattr(r,'attempt'+k)} / {getattr(r,'buy'+k)} / {getattr(r,'pnl'+k):+.2f}"
                for k in "123"
            )
            delta = "—" if pd.isna(r.change_yuan) else f"{r.change_yuan:+.2f}"
            gate = "总" if r.source == "qq" else "分腿"
            lines.append(
                f"{gate}|{r.case}|{r.step}|{r.ret:+.3%}|{delta}|{r.dd:.3%}|{r.trades}|{r.hits}/{r.events}|{legs}"
            )
        lines.append("")
    lines += [
        "## 常规情景的成交变化",
        "",
        "按入场日和代码匹配，每笔汇总全部卖出行的含费损益。同笔差额包含仓位、现金路径等影响。",
        "",
        "闸门|步骤|腿|移除笔数|移除原损益|新增笔数|新增损益|同笔差额",
        "---|---|---|---:|---:|---:|---:|---:",
    ]
    for source in ["qq", "qq_scope"]:
        for i in range(1, 5):
            for leg in range(1, 4):

                def pnl(step):
                    t = pd.read_csv(out / f"{source}_{step}_after/normal_orders.csv")
                    return (
                        t[(t.leg == leg) & (t.side == "sell")]
                        .groupby(["entry", "code"])
                        .pnl.sum()
                    )

                a, b = pnl(i - 1), pnl(i)
                gone = a[~a.index.isin(b.index)]
                new = b[~b.index.isin(a.index)]
                lines.append(
                    f"{source}|{i-1} → {i}|{leg}|{len(gone)}|{gone.sum():+.2f}|{len(new)}|{new.sum():+.2f}|{(b-a).sum():+.2f}"
                )
    (docs / "route-b-tables.md").write_text(
        "\n".join(lines) + "\n", encoding="utf8", newline="\n"
    )
    manifest = []
    for p in sorted((out / "em").rglob("*.parquet")):
        manifest.append(
            dict(
                path=p.relative_to(out).as_posix(),
                rows=len(pd.read_parquet(p)),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
        )
    pd.DataFrame(manifest).to_csv(
        docs / "route-b-manifest.csv", index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path("docs"))
