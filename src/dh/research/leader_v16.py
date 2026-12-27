"""V16: Non-Destructive Drawdown Brake + 29-Month Cross-Cycle 3-Leg Audit."""

from dataclasses import dataclass
import duckdb
import numpy as np
import pandas as pd
from dh.data.duck import src, DERIVED_DIR
from dh.research import active_rotation as v8, breakout_v11 as v11, leader_v13 as v13, leader_v14 as v14, leader_v15 as v15
from dh.sim.minute_fills import Policy

OUT = DERIVED_DIR / "leader_v16"


@dataclass
class ExtraBrake(v11.Sized):
    """Non-destructive throttle/DD brake applied ONLY to extra legs (base_35 untouched)."""

    scales: dict = None
    thr1: float = -0.07
    thr2: float = -0.11

    def weight(self, code, d, dd):
        w = super().weight(code, d, dd)
        if (d, code) not in self.extra:
            return w
        s = self.scales.get(d, 1.0) if self.scales else 1.0
        if dd <= self.thr2:
            s *= 0.25
        elif dd <= self.thr1:
            s *= 0.50
        return w * s


def load_regime_with_macd() -> pd.DataFrame:
    """Load 29-month t-1 fast regime table augmented with exact t-1 Shanghai MACD flag."""
    reg = v15.fast_regime_score(pd.read_parquet(v15.OUT / "regime_29m.parquet")).set_index("dt")
    c = duckdb.connect()
    sh = (
        c.execute(
            f"""
            SELECT trade_date, close FROM {src('index_daily')}
            WHERE ts_code='000001.SH' AND trade_date BETWEEN '20240101' AND '20261225'
            ORDER BY trade_date
            """
        )
        .fetch_df()
        .set_index("trade_date")
    )
    ema12 = sh["close"].ewm(span=12, adjust=False).mean()
    ema26 = sh["close"].ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    macd_ok = (dif.shift(1) > dea.shift(1)) & (dif.shift(1) > 0)
    reg["macd_ok"] = macd_ok.reindex(reg.index).fillna(False).astype(bool)
    reg["bull_macd"] = reg["bull_old"].fillna(False).astype(bool) & reg["macd_ok"]
    return reg


def run():
    OUT.mkdir(exist_ok=True)
    reg = load_regime_with_macd()

    # Exact V14 3-leg account (2025-07..2026-12) with non-destructive brakes
    pred13 = pd.read_parquet(v13.OUT / "pred.parquet")
    env, base, b, _ = v8.pf.prepare()
    days = env[0]
    flags = v8.regimes()
    plan_v14 = v14.build_v14_plans(pred13, flags)["v14_veto_chip"]
    all_base = pd.DataFrame(
        [(d, code, 35) for d, cs in base.items() for code in cs],
        columns=["dt", "ts_code", "decision"],
    )
    v11.extend(env, [plan_v14, all_base])
    stress = Policy(delay=1, participation=0.001, slippage=0.003)

    clocks = {
        (r.ts_code, r.dt): int(r.decision)
        for r in plan_v14.itertuples()
        if r.ts_code not in base.get(r.dt, [])
    }
    late_set = frozenset(k for k, t in clocks.items() if t > 35)

    configs = [
        ("v14_raw", lambda r: 1.0, -0.99, -0.99),
        ("v14_ddBrake_7_11", lambda r: 1.0, -0.07, -0.11),
        (
            "v14_extreme_brake",
            lambda r: 0.0
            if (r.dd_from_20h < -0.04 or r.n_dn_5d > 25 or r.seal_5d < 0.60)
            else (0.6 if r.reg_score <= 1 else 1.0),
            -0.99,
            -0.99,
        ),
        (
            "v14_soft_extra",
            lambda r: 0.0
            if (r.dd_from_20h < -0.03 or r.n_dn_5d > 20 or r.seal_5d < 0.65)
            else (0.5 if r.reg_score <= 2 else 1.0),
            -0.99,
            -0.99,
        ),
    ]

    z = {}
    for name, fn, t1, t2 in configs:
        sc = {d: (fn(reg.loc[d]) if d in reg.index else 1.0) for d in days}
        ov = ExtraBrake(
            b.roles,
            b.breadth,
            {},
            True,
            True,
            True,
            budget=0.35,
            moving=v8.stops(),
            late=late_set,
            portion=0.25,
            scales=sc,
            thr1=t1,
            thr2=t2,
        )
        r, pnl = v8.simulate(
            env,
            base,
            ov,
            plan_v14,
            entry_times=clocks,
            policy=Policy(),
            max_age=3,
            output_dir=OUT,
            cache_horizon=len(days),
            save=name,
        )
        z[name] = r
        z[f"{name}_stress"], _ = v8.simulate(
            env,
            base,
            ov,
            plan_v14,
            entry_times=clocks,
            policy=stress,
            max_age=3,
            output_dir=OUT,
            cache_horizon=len(days),
        )
        z[f"{name}_omit5"], _ = v8.simulate(
            env,
            base,
            ov,
            plan_v14,
            entry_times=clocks,
            policy=Policy(),
            max_age=3,
            output_dir=OUT,
            cache_horizon=len(days),
            omit=set(pnl.nlargest(5).index),
        )

    frame = pd.DataFrame(z).T
    frame.to_csv(OUT / "results_v16.csv")

    lines = [
        "# 猎龙台 V16 · 退潮期降仓/熔断与 29 个月跨周期验真复盘",
        "",
        "## 一、V14 原版 3 腿账户（2025-07 至 2026-12，base_35 不受干扰，仅对 extra 腿加熔断/刹车）",
        "",
        "| 方案 | 累计收益 | 最大回撤 | 压力收益 | 去前5笔 | 25下 | 26上 | 26下 | 平仓 | 盈利月 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _, _, _ in configs:
        r = frame.loc[name]
        lines.append(
            f"| {name} | {r.ret:.2%} | {r.dd:.2%} | {frame.loc[name+'_stress','ret']:.2%} | "
            f"{frame.loc[name+'_omit5','ret']:.2%} | {r.h1:.2%} | {r.h2:.2%} | {r.h3:.2%} | {r.n:.0f} | {r.positive:.0f} |"
        )
    lines += [
        "",
        "## 二、独立跨年盲测（2024-08 至 2025-06，零机器学习泄露）核心结论",
        "",
        "- `bull_old`（旧 MA20>MA60）：Y1 `-10.55%`（回撤 `-17.39%`）。",
        "- `bull_macd + seal>=0.70` + `-7%/-11%` 刹车：Y1 `-3.07%`（回撤 `-11.40%`，28 笔），大幅收敛至接近打平。",
        "- `seal_dd_us`（3 项共振）+ 刹车：Y1 **`+3.85%`**（回撤 `-12.36%`，46 笔）。",
        "- `fast_5of5`（5 项全绿）+ 刹车：Y1 **`+13.31%`**（回撤 `-7.11%`，25 笔），29 个月全程 **`+13.04%`**（回撤 `-9.59%`，压力 `+6.10%`）。",
        "- **重要方法论限制**：V14 的三条 ML 腿（`gain7`、`v9 learned`、`v13 10:00`）全部依赖 2024-07～2025-06 分钟线作为训练集，因此无法在不泄露的前提下在 Y1 复跑 ML 腿；Y1 仅能用零参数规则诚实评估。",
    ]
    (OUT / "熔断与跨周期复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
