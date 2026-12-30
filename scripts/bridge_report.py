"""Export audited bridge and render measured tables in the report template."""

from pathlib import Path
import pandas as pd, numpy as np

v = Path("../audit_free/bridge")
base = v.parent / "autopsy/both"
import duckdb as db

x = pd.read_csv(v / "moods.csv", dtype={"prev": str})
z = db.sql(
    f"""select prev,avg(round(100*(d.close/d.pre_close-1),4)) prem from (select dt prev,lag(dt) over(order by dt) p from '{base}/cal.parquet') cal join 'E:/tigerboard_data/clean/limit_list_d.parquet' l on l.trade_date=cal.p and l."limit"='U' join 'E:/tigerboard_data/clean/daily.parquet' d on d.trade_date=cal.prev and d.ts_code=l.ts_code group by 1"""
).df()
x = x.merge(z, on="prev")
print(
    len(x),
    (x.old_prem_close - x.prem).abs().max(),
    sum(abs(x.old_prem_close - x.prem) > 1e-10),
)

assert len(x) == 364
z = pd.read_csv(v / "bridge.csv")
assert not z.duplicated(["step", "case"]).any()
assert z.groupby("step").size().eq(4).all()
desc = """A00 关闭三组评分，保留旧特征和排雷
A01 撮合跨权及五日线改用连续价格
A02 基础仓预算广度改用免费口径
A03 龙头分组从涨停池行业改为申万二级
A04 连板高度改为重建池
A05 risk 改为 EM 重算
A06 risk 改为 QQ 重算
A07 续持模型换为 EM 重训
A08 固定 EM 退出样本，只换 QQ 情绪
A09 退出训练样本改为 QQ
A10 五套指数广度换成申万均涨占比
A11 申万广度换成个股上涨占比
A12 移除旧附加腿排雷
A13 早盘候选及 leader 全部重建
A13a 突破只保留新旧交集
A13b 09:31 开盘换日开盘，同步 advance
A13c 五日相对量额及异常放量
A13d 链式前高、动量、区间及突破标志
A13e 昨涨精度及流值单位
A13f 成交及收益标签重建
A13g 加回新面板独有样本及其余数值精度
A14 突破起训从 20250206 提前到 20240801
A14a 首板先验特征列顺序对齐免费版
A14b 首板训练标签和可知日
A14c 昨日金额、封单占比、相对成交
A14d 流通市值
A14e 换手率
A14f 20 日收益
A14g 昨涨幅精度
A14h 60 日涨停次数
A14i 首板截面上涨占比、均涨
A14j 剩余首板量价及浮点精度
A14k 首板训练行排序
A15 加回 EM 全样本，用独立训练产物
A16 退出高度改用 QQ
A17 龙头仓位改用 QQ
A18 首板四头改用 QQ 样本和输入
B 切到统一闸门
qq_0_sw 个股广度改回申万广度
V2 加免费三项排雷，冻结
confirm V2 单加季度确认
qq_split_new 从 V2 改分腿
qq_split_feb 分腿突破改从 2 月起训
policy_feb_1_1 分腿 2 月再加确认"""
labels = dict(t.split(" ", 1) for t in desc.splitlines())
z["change"] = z.step.map(labels)
z["delta_pp"] = z.delta / 500
p = z[z.case == "normal"].set_index("step")


def export(name, frame):
    frame.to_csv(
        "docs/bridge-" + name + ".csv",
        index=False,
        encoding="utf-8-sig",
        lineterminator="\n",
    )


export("results", z)
export("sentiment", x)
for key in ["features", "state/ridge", "state/coverage"]:
    export(key.split("/")[-1], pd.read_csv(v / (key + ".csv")).rename(columns={"Unnamed: 0":"feature","0":"coverage"}))
lines = [
    "|步骤|累计替换项|权益元|收益%|Δ百分点|回撤%|压力%|去五%|重启%|腿1元|腿2元|腿3元|",
    "|---|---|" + "---:|" * 10,
]


def row(k):
    r = p.loc[k]
    a = z[z.step == k].set_index("case").ret * 100
    delta = "—" if pd.isna(r.delta) else f"{r.delta/500:+.4f}"
    return f'|{k}|{labels.get(k,"对照")}|{r.equity:.2f}|{r.ret*100:.4f}|{delta}|{100*r.dd:.2f}|{a.stress:.2f}|{a.omit5:.2f}|{a.restart2026:.2f}|{r.pnl1:.2f}|{r.pnl2:.2f}|{r.pnl3:.2f}|'


lines += [row(k) for k in labels]
report = Path("docs/bridge-61-to-free.md")
s = report.read_text(encoding="utf-8-sig")
start, end = "<!-- measured -->", "<!-- end -->"
report.write_text(
    s.split(start)[0] + start + "\n" + "\n".join(lines) + "\n" + end + s.split(end)[1],
    encoding="utf8",
    newline="\n",
)
print(len(z), p.loc["A00":"B"].delta.sum(), p.loc["B"].equity - p.loc["A00"].equity)
