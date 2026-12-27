"""V15: 29-Month Cross-Cycle Validator + Fast Sentiment & Overnight Macro Regime Engine."""

from dataclasses import replace
import numpy as np
import pandas as pd
from dh.data.duck import DERIVED_DIR
from dh.research import active_rotation as v8, breakout_v11 as v11, leader_v13 as v13, leader_v14 as v14
from dh.sim.minute_fills import Policy

OUT = DERIVED_DIR / "leader_v15"


def fast_regime_score(reg: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly t-1 5-point fast sentiment + overnight macro regime score (0..5)."""
    df = reg.copy()
    df["c_seal"] = (df["seal_5d"] >= 0.70).astype(int)
    df["c_dn"] = (df["n_dn_5d"] <= 15).astype(int)
    df["c_dd"] = (df["dd_from_20h"] >= -0.02).astype(int)
    df["c_us"] = (df["us_ret"].fillna(0.0) >= 0.0).astype(int)
    df["c_hsi"] = (df["hsi_ret"].fillna(0.0) >= 0.0).astype(int)
    df["reg_score"] = df["c_seal"] + df["c_dn"] + df["c_dd"] + df["c_us"] + df["c_hsi"]
    df["gate_5of5"] = df["reg_score"] >= 5
    df["gate_seal_dd_us"] = (df["c_seal"] == 1) & (df["c_dd"] == 1) & (df["c_us"] == 1)
    return df


def _trade_ret_29m(row, cost=0.003):
    entry = row.px36 * row.adj_factor
    if not np.isfinite(entry) or entry <= 0:
        return np.nan
    c0_ret = row.cl0 / entry - 1.0
    if (not row.lim0) and (c0_ret <= -0.03 or c0_ret >= 0.15):
        if (not row.dn1) and np.isfinite(row.op1):
            return row.op1 / entry - 1.0 - cost
    if np.isfinite(row.cl1):
        c1_ret = row.cl1 / entry - 1.0
        if (not row.lim1) and (c1_ret <= -0.03 or c1_ret >= 0.15):
            if (not row.dn2) and np.isfinite(row.op2):
                return row.op2 / entry - 1.0 - cost
    if (not row.dn3) and np.isfinite(row.op3):
        return row.op3 / entry - 1.0 - cost
    if np.isfinite(row.op4):
        return row.op4 / entry - 1.0 - cost
    return np.nan


def evaluate_29m():
    """Run unified 29-month (2024-08..2026-12) cross-cycle check on morning Top-1."""
    reg = fast_regime_score(pd.read_parquet(OUT / "regime_29m.parquet"))
    cand = pd.read_parquet(OUT / "cand_29m.parquet")
    for bcol in ("lim0", "lim1", "lim2", "dn1", "dn2", "dn3"):
        cand[bcol] = cand[bcol].fillna(False).astype(bool)

    r_imb = cand.groupby("dt")["auc_imb_925"].rank(pct=True).fillna(0.5)
    r_vol = cand.groupby("dt")["auc_vol_growth"].rank(pct=True).fillna(0.5)
    r_can = (1.0 - cand.groupby("dt")["auc_cancel_drop"].rank(pct=True)).fillna(0.5)
    cand["l2_score"] = (r_imb + r_vol + r_can) / 3.0
    cand["sup_rank"] = (
        cand.groupby("dt")["support_5"]
        .rank(pct=True)
        .where(cand["chip_sum"].notna(), 0.5)
        .fillna(0.5)
    )
    cand["score_v14"] = 0.72 * cand["leader"] + 0.18 * cand["l2_score"] + 0.10 * cand["sup_rank"]

    clean = ~(
        cand["unlock_14d_ratio"].fillna(0.0).ge(2.0)
        | cand["recent_reduce"].fillna(0).ge(1)
        | cand["block_min_disc"].fillna(0.0).lt(-0.05)
    )
    df = cand[clean].copy()
    df["can_buy"] = df["px36"].notna() & (df["hi36"] < df["up_limit"] - 0.005) & (df["vol36"] >= 200)
    top1 = df.sort_values(["dt", "score_v14", "ts_code"], ascending=[True, False, True]).drop_duplicates("dt").copy()
    top1["ret_n"] = [_trade_ret_29m(r, 0.003) if r.can_buy else np.nan for r in top1.itertuples()]
    top1["ret_s"] = [_trade_ret_29m(r, 0.007) if r.can_buy else np.nan for r in top1.itertuples()]
    top1 = top1[top1["ret_n"].notna()].merge(reg, on="dt", how="left")

    def half_lbl(d):
        if d < "20250101":
            return "24H2"
        if d < "20250701":
            return "25H1"
        if d < "20260101":
            return "25H2"
        if d < "20260701":
            return "26H1"
        return "26H2"

    top1["half"] = [half_lbl(d) for d in top1["dt"]]
    top1["yr"] = np.where(top1["dt"] < "20250701", "Y1", "Y2")

    def summarize(sub, w=0.35):
        if len(sub) == 0:
            return dict(n=0, ret=0.0, dd=0.0, stress=0.0, win=0.0)
        eq, pk, dd = 1.0, 1.0, 0.0
        for r in sub["ret_n"]:
            eq *= 1.0 + w * r
            pk = max(pk, eq)
            dd = min(dd, eq / pk - 1.0)
        eq_s = float(np.prod(1.0 + w * sub["ret_s"]) - 1.0)
        return dict(n=len(sub), ret=eq - 1.0, dd=dd, stress=eq_s, win=float((sub["ret_n"] > 0).mean()))

    rows = []
    for name, mask in (
        ("old_bull (MA20>MA60)", top1["bull_old"].fillna(False).astype(bool)),
        ("v15_seal_dd_us", top1["gate_seal_dd_us"]),
        ("v15_fast_5of5", top1["gate_5of5"]),
    ):
        sub = top1[mask]
        a = summarize(sub)
        y1 = summarize(sub[sub["yr"] == "Y1"])
        y2 = summarize(sub[sub["yr"] == "Y2"])
        row = dict(
            gate=name,
            n_all=a["n"],
            ret_all=a["ret"],
            dd_all=a["dd"],
            stress_all=a["stress"],
            y1_n=y1["n"],
            y1_ret=y1["ret"],
            y2_n=y2["n"],
            y2_ret=y2["ret"],
        )
        for h in ("24H2", "25H1", "25H2", "26H1", "26H2"):
            row[h] = summarize(sub[sub["half"] == h])["ret"]
        rows.append(row)
    res_29m = pd.DataFrame(rows)
    res_29m.to_csv(OUT / "cross_cycle_29m.csv", index=False)
    return res_29m, reg


def evaluate_50k(reg: pd.DataFrame):
    """Integrate V15 fast regime gates into the exact 50k pure-stock V14 engine (2025-07..2026-12)."""
    pred13 = pd.read_parquet(v13.OUT / "pred.parquet")
    env, base, b, _ = v8.pf.prepare()
    days = env[0]
    flags = v8.regimes()

    v14_plans = v14.build_v14_plans(pred13, flags)
    days_5of5 = set(reg.loc[reg["gate_5of5"], "dt"])
    days_3 = set(reg.loc[reg["gate_seal_dd_us"], "dt"])
    days_4of5 = set(reg.loc[reg["reg_score"] >= 4, "dt"])

    # Also build full-universe V14 morning candidate picks across ALL 2025-07..2026-12 days gated by V15!
    rc = pd.read_parquet(v14.RISK_CHIPS)
    auc = pd.read_parquet(v13.AUCTION_FEAT)
    cand = pd.read_parquet(DERIVED_DIR / "multi_v9/candidates.parquet")
    cand["dt"] = cand["dt"].astype(str)
    c = cand.merge(auc, on=["ts_code", "dt"], how="left").merge(rc, on=["ts_code", "dt"], how="left")
    c["learned_r"] = c.groupby("dt")["learned"].rank(pct=True)
    c["v9_score"] = 0.8 * c["leader"] + 0.2 * c["learned_r"]
    c["l2_score"] = v13.l2_auction_rank(c)
    c["sup_rank"] = c.groupby("dt")["support_5"].rank(pct=True).where(c["chip_sum"].notna(), 0.5).fillna(0.5)
    c["v14_chip"] = 0.72 * c["v9_score"] + 0.18 * c["l2_score"] + 0.10 * c["sup_rank"]
    c_clean = c[v14.minefield_mask(c)]

    morn_all = (
        c_clean.sort_values(["dt", "v14_chip", "ts_code"], ascending=[True, False, True])
        .drop_duplicates("dt")[["ts_code", "dt"]]
        .assign(decision=35)
    )
    late_v14 = v14_plans["v14_veto_chip"].query("decision > 35")[["ts_code", "dt", "decision"]]

    plans = {
        "v12_ref": v14_plans["v12_ref"],
        "v14_veto_chip": v14_plans["v14_veto_chip"],
        # Replace old bull gate on morning leg with V15 5of5 (cross-cycle winner)
        "v15_morn_5of5": pd.concat([morn_all[morn_all["dt"].isin(days_5of5)], late_v14]).drop_duplicates("dt"),
        # Replace old bull gate with V15 seal+dd+us (more active cross-cycle winner)
        "v15_morn_seal_dd_us": pd.concat([morn_all[morn_all["dt"].isin(days_3)], late_v14]).drop_duplicates("dt"),
        # Hybrid: V14 morning filtered by V15 4of5 (keeps V14 + drops weak sentiment/macro days)
        "v15_v14_x_4of5": pd.concat(
            [v14_plans["v14_veto_chip"].query("decision == 35 & dt in @days_4of5"), late_v14]
        ).drop_duplicates("dt"),
    }

    all_base = pd.DataFrame(
        [(d, code, 35) for d, cs in base.items() for code in cs],
        columns=["dt", "ts_code", "decision"],
    )
    v11.extend(env, [*plans.values(), all_base])

    o = v11.Sized(b.roles, b.breadth, {}, True, True, True, budget=0.35, moving=v8.stops())
    stress = Policy(delay=1, participation=0.001, slippage=0.003)
    z = {}

    def sim(name, plan, w=0.35, late=0.25, policy=Policy(), save=False, omit=(), account=env):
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
        z[name], pnl = v8.simulate(
            account,
            base,
            overlay,
            plan,
            entry_times=clocks,
            policy=policy,
            max_age=3,
            output_dir=OUT,
            cache_horizon=len(days),
            save=name if save else None,
            omit=omit,
        )
        return pnl

    configs = [
        ("v12_ref", "v12_ref", 0.30, 0.20),
        ("v14_veto_chip_35_25", "v14_veto_chip", 0.35, 0.25),
        ("v15_morn_5of5_35_25", "v15_morn_5of5", 0.35, 0.25),
        ("v15_morn_seal_dd_us_35_25", "v15_morn_seal_dd_us", 0.35, 0.25),
        ("v15_v14_x_4of5_35_25", "v15_v14_x_4of5", 0.35, 0.25),
    ]
    for name, pkey, w, late in configs:
        plan = plans[pkey]
        plan[["ts_code", "dt", "decision"]].to_csv(OUT / f"{name}_plan.csv", index=False)
        pnl = sim(name, plan, w=w, late=late, save=True)
        sim(f"{name}_stress", plan, w=w, late=late, policy=stress, save=True)
        for num in (3, 5):
            sim(f"{name}_omit{num}", plan, w=w, late=late, omit=set(pnl.nlargest(num).index))
        for start in ("20260101", "20260701"):
            sim(f"{name}_{start}", plan, w=w, late=late, account=([d for d in days if d >= start], *env[1:]))

    frame = pd.DataFrame(z).T
    frame.to_csv(OUT / "results_50k.csv")
    return frame, [c[0] for c in configs]


def run():
    OUT.mkdir(exist_ok=True)
    res_29m, reg = evaluate_29m()
    frame, keys = evaluate_50k(reg)

    lines = [
        "# 猎龙台 V15 · 29 个月跨周期验真与快节奏情绪/外盘择时复盘",
        "",
        "## 一、29 个月全周期早盘单腿盲测（2024-08-01 至 2026-12-25，35% 单笔仓位）",
        "",
        "| 择时方案 | Y1(24-25) | Y2(25-26) | 全29月累计 | 最大回撤 | 压力收益 | 24H2 | 25H1 | 25H2 | 26H1 | 26H2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res_29m.itertuples():
        lines.append(
            f"| {r.gate} | {r.y1_ret:+.1%} ({r.y1_n}笔) | {r.y2_ret:+.1%} ({r.y2_n}笔) | "
            f"{r.ret_all:+.1%} | {r.dd_all:.1%} | {r.stress_all:+.1%} | "
            f"{r._10:+.1%} | {r._11:+.1%} | {r._12:+.1%} | {r._13:+.1%} | {r._14:+.1%} |"
        )

    lines += [
        "",
        "## 二、接入 5 万元纯股票完整账户（2025-07-01 至 2026-12-25，与 V12/V14 完全同口径）",
        "",
        "| 方案 | 累计收益 | 最大回撤 | 收益/回撤 | 压力收益 | 25下 | 26上 | 26下 | 平仓 | 盈利月 | 去前3笔 | 去前5笔 | 26年初重启 | 26年7月重启 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        r = frame.loc[k]
        calmar = r.ret / max(1e-6, abs(r.dd))
        lines.append(
            f"| {k} | {r.ret:.2%} | {r.dd:.2%} | {calmar:.2f}x | {frame.loc[k+'_stress','ret']:.2%} | "
            f"{r.h1:.2%} | {r.h2:.2%} | {r.h3:.2%} | {r.n:.0f} | {r.positive:.0f} | "
            f"{frame.loc[k+'_omit3','ret']:.2%} | {frame.loc[k+'_omit5','ret']:.2%} | "
            f"{frame.loc[k+'_20260101','ret']:.2%} | {frame.loc[k+'_20260701','ret']:.2%} |"
        )

    report_path = OUT / "跨周期复盘.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
