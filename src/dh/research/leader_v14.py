"""V14: L2 Call-Auction + Point-in-Time Minefield Veto + Cyq_Chips Support."""

from dataclasses import replace
import numpy as np
import pandas as pd
from dh.data.duck import DERIVED_DIR
from dh.research import active_rotation as v8, breakout_v11 as v11, leader_v13 as v13
from dh.research.multisource import block_delta
from dh.sim.minute_fills import Policy

OUT = DERIVED_DIR / "leader_v14"
RISK_CHIPS = DERIVED_DIR / "v14_risk_chips.parquet"


def minefield_mask(df):
    """True = clean (passes point-in-time minefield veto); False = vetoed."""
    bad = (
        df["in_alert"].fillna(0).ge(1)
        | df["recent_high_shock"].fillna(0).ge(1)
        | df["unlock_14d_ratio"].fillna(0.0).ge(2.0)
        | df["recent_reduce"].fillna(0).ge(1)
        | df["block_min_disc"].fillna(0.0).lt(-0.05)
    )
    return ~bad


def build_v14_plans(pred13, flags):
    """Build V12 ref, V13 ref, and V14 minefield-vetoed + chip-support plans."""
    v9_sig = pd.read_csv(
        DERIVED_DIR / "multi_v9/raw_learned_0.2_signals.csv", dtype={"dt": str}
    )
    active_days = set(v9_sig["dt"].unique())
    v9_base = v9_sig[["ts_code", "dt"]].assign(decision=35)
    v11_late60 = pd.read_csv(v11.OUT / "late60_plan.csv", dtype={"dt": str}).query(
        "decision>35"
    )[["ts_code", "dt", "decision"]]

    rc = pd.read_parquet(RISK_CHIPS)
    auc = pd.read_parquet(v13.AUCTION_FEAT)
    cand = pd.read_parquet(DERIVED_DIR / "multi_v9/candidates.parquet")
    cand["dt"] = cand["dt"].astype(str)

    c = (
        cand[cand["dt"].isin(active_days)]
        .merge(auc, on=["ts_code", "dt"], how="left")
        .merge(rc, on=["ts_code", "dt"], how="left")
    )
    c["learned_r"] = c.groupby("dt")["learned"].rank(pct=True)
    c["v9_score"] = 0.8 * c["leader"] + 0.2 * c["learned_r"]
    c["l2_score"] = v13.l2_auction_rank(c)
    c["sup_rank"] = (
        c.groupby("dt")["support_5"]
        .rank(pct=True)
        .where(c["chip_sum"].notna(), 0.5)
        .fillna(0.5)
    )
    c["v13_s20"] = 0.80 * c["v9_score"] + 0.20 * c["l2_score"]
    c["v14_chip"] = 0.72 * c["v9_score"] + 0.18 * c["l2_score"] + 0.10 * c["sup_rank"]

    # 10:00 confirmed breakout (V13 wide60 + optional V14 minefield veto)
    p13 = pred13.merge(rc, on=["ts_code", "dt"], how="left")
    hot_wide = p13[
        p13.gain.between(0.02, 0.06) & p13.abnormal.ge(1.5) & p13.retreat.ge(-0.01)
    ].copy()
    conf_wide = hot_wide[
        hot_wide.edge.ge(0)
        & (hot_wide.decision == 60)
        & (hot_wide.slope >= 0.003)
        & (hot_wide.distance < 0.025)
    ]
    mom_wide = v8.gate(conf_wide, flags, "momentum")
    mom_wide = mom_wide[
        mom_wide.auc_cancel_drop.isna() | (mom_wide.auc_cancel_drop <= 0.03)
    ]

    p_w60_v13 = (
        mom_wide.sort_values(
            ["dt", "decision", "score_lim", "ts_code"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates("dt")[["ts_code", "dt", "decision"]]
    )
    mom_wide_v14 = mom_wide[minefield_mask(mom_wide)]
    p_w60_v14 = (
        mom_wide_v14.sort_values(
            ["dt", "decision", "score_lim", "ts_code"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates("dt")[["ts_code", "dt", "decision"]]
    )

    c_clean = c[minefield_mask(c)]

    def pick_morn(df, col):
        return (
            df.sort_values(["dt", col, "ts_code"], ascending=[True, False, True])
            .drop_duplicates("dt")[["ts_code", "dt"]]
            .assign(decision=35)
        )

    plans = {
        "v12_ref": pd.concat([v9_base, v11_late60]).drop_duplicates("dt"),
        "v13_ref": pd.concat([pick_morn(c, "v13_s20"), p_w60_v13]).drop_duplicates("dt"),
        "v14_veto": pd.concat([pick_morn(c_clean, "v13_s20"), p_w60_v14]).drop_duplicates("dt"),
        "v14_veto_chip": pd.concat([pick_morn(c_clean, "v14_chip"), p_w60_v14]).drop_duplicates("dt"),
    }
    return plans


def run():
    OUT.mkdir(exist_ok=True)
    pred13 = pd.read_parquet(v13.OUT / "pred.parquet")
    env, base, b, _ = v8.pf.prepare()
    days = env[0]
    flags = v8.regimes()
    plans = build_v14_plans(pred13, flags)

    all_base = pd.DataFrame(
        [(d, code, 35) for d, cs in base.items() for code in cs],
        columns=["dt", "ts_code", "decision"],
    )
    v11.extend(env, [*plans.values(), all_base])

    o = v11.Sized(
        b.roles, b.breadth, {}, True, True, True, budget=0.30, moving=v8.stops()
    )
    stress = Policy(delay=1, participation=0.001, slippage=0.003)
    z = {}

    def sim(name, plan, w=0.30, late=0.20, policy=Policy(), save=False, omit=(), account=env):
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
        ("v13_ref", "v13_ref", 0.30, 0.20),
        ("v14_veto", "v14_veto", 0.30, 0.20),
        ("v14_veto_chip", "v14_veto_chip", 0.30, 0.20),
        ("v13_ref_35_25", "v13_ref", 0.35, 0.25),
        ("v14_veto_35_25", "v14_veto", 0.35, 0.25),
        ("v14_veto_chip_35_25", "v14_veto_chip", 0.35, 0.25),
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
        for tag, pol in (
            ("delay", Policy(delay=1)),
            ("thin", Policy(participation=0.001)),
            ("slip", Policy(slippage=0.003)),
            ("adverse", Policy(adverse=True)),
        ):
            sim(f"{name}_{tag}", plan, w=w, late=late, policy=pol)

    frame = pd.DataFrame(z).T
    frame.to_csv(OUT / "results.csv")
    write_report(frame, [c[0] for c in configs])
    return frame


def write_report(z, keys):
    def nav(k):
        return pd.read_csv(OUT / f"{k}_nav.csv", index_col="day").equity

    ref12 = nav("v12_ref")
    lines = [
        "# 猎龙台 V14 · 排雷 + 筹码支撑 + L2 竞价复盘",
        "",
        "2025-07-01 至 2026-12-25，5 万元纯股票账户，与 V12/V13 完全同口径。",
        "",
        "| 方案 | 累计收益 | 最大回撤 | 收益/回撤 | 压力收益 | 25下 | 26上 | 26下 | 平仓 | 盈利月 | 去前三笔 | 去前五笔 | 26年初重启 | 26年7月重启 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        r = z.loc[k]
        calmar = r.ret / max(1e-6, abs(r.dd))
        lines.append(
            f"| {k} | {r.ret:.2%} | {r.dd:.2%} | {calmar:.2f}x | {z.loc[k+'_stress','ret']:.2%} | "
            f"{r.h1:.2%} | {r.h2:.2%} | {r.h3:.2%} | {r.n:.0f} | {r.positive:.0f} | "
            f"{z.loc[k+'_omit3','ret']:.2%} | {z.loc[k+'_omit5','ret']:.2%} | "
            f"{z.loc[k+'_20260101','ret']:.2%} | {z.loc[k+'_20260701','ret']:.2%} |"
        )
    (OUT / "排雷筹码复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
