"""V13: L2 Call-Auction Dynamics + Dense Limit-Up Proxy Walk-Forward System."""

from dataclasses import replace
import numpy as np
import pandas as pd
import lightgbm as lgb
from dh.data.duck import src, connect, DERIVED_DIR
from dh.research import active_rotation as v8, breakout_v11 as v11
from dh.research.multisource import block_delta
from dh.sim.minute_fills import Policy

OUT = DERIVED_DIR / "leader_v13"
AUCTION_FEAT = DERIVED_DIR / "auction_l2_features.parquet"

L2_COLS = [
    "auc_lift",
    "auc_surge_last",
    "auc_cancel_drop",
    "auc_imb_925",
    "auc_vol_growth",
    "auc_log_vol925",
]
PREV_COLS = [
    "turnover_rate_f",
    "log_pe",
    "pb",
    "winner_rate",
    "chip_width",
    "dc_rate",
    "ths_d5",
    "rz_net_ratio",
]
V13_FIELDS = v11.FIELDS + L2_COLS + PREV_COLS


def build_dataset():
    """Enrich V11 training snapshots with strictly point-in-time L2 auction + t-1 features."""
    OUT.mkdir(exist_ok=True)
    x = pd.read_parquet(v11.OUT / "training.parquet")
    if not (x.prev < x.dt).all():
        raise ValueError("future prev date detected")

    if AUCTION_FEAT.exists():
        auc = pd.read_parquet(AUCTION_FEAT)[["ts_code", "dt"] + L2_COLS]
        x = x.merge(auc, on=["ts_code", "dt"], how="left")
    else:
        for col in L2_COLS:
            x[col] = np.nan

    with connect(4) as c:
        keys = x[["ts_code", "dt", "prev"]].drop_duplicates()
        c.register("k13", keys)
        extra = c.execute(
            f"""
            SELECT k.ts_code, k.dt, k.prev,
                   db.turnover_rate_f,
                   LN(1 + GREATEST(0, LEAST(1000, COALESCE(db.pe_ttm, 0)))) AS log_pe,
                   db.pb,
                   cyq.winner_rate,
                   (cyq.cost_85pct - cyq.cost_15pct)/NULLIF(cyq.cost_50pct, 0) AS chip_width,
                   mfd.net_amount_rate AS dc_rate,
                   mft.net_d5_amount AS ths_d5,
                   (mg.rzmre - mg.rzche)/NULLIF(mg.rzye, 0) AS rz_net_ratio,
                   (d0.close >= l0.up_limit - 0.01)::INT AS y_limit_today
            FROM k13 k
            LEFT JOIN {src('daily_basic')} db ON db.trade_date=k.prev AND db.ts_code=k.ts_code
            LEFT JOIN {src('cyq_perf')} cyq ON cyq.trade_date=k.prev AND cyq.ts_code=k.ts_code
            LEFT JOIN {src('moneyflow_dc')} mfd ON mfd.trade_date=k.prev AND mfd.ts_code=k.ts_code
            LEFT JOIN {src('moneyflow_ths')} mft ON mft.trade_date=k.prev AND mft.ts_code=k.ts_code
            LEFT JOIN {src('margin_detail')} mg ON mg.trade_date=k.prev AND mg.ts_code=k.ts_code
            LEFT JOIN {src('daily')} d0 ON d0.trade_date=k.dt AND d0.ts_code=k.ts_code
            LEFT JOIN {src('stk_limit')} l0 ON l0.trade_date=k.dt AND l0.ts_code=k.ts_code
            """
        ).fetch_df()
    x = x.merge(extra, on=["ts_code", "dt", "prev"], how="left")
    x["y_limit_today"] = x["y_limit_today"].fillna(0).astype(int)
    x.to_parquet(OUT / "training.parquet", index=False)
    return x


def walk_v13(x):
    """Strict quarterly expanding walk-forward with 5-day purge, zero future leakage."""
    if not (x.prev < x.dt).all():
        raise ValueError("future features")
    dates = sorted(x.dt.unique())
    parts = []
    audit = []
    for q, g in x[x.dt >= "20250701"].groupby(pd.to_datetime(x.dt).dt.to_period("Q")):
        cut = dates[dates.index(g.dt.min()) - 5]
        train = x[x.known.fillna("99999999") < cut]
        sold = train[train.net.notna()]
        out = g[
            [
                "ts_code",
                "dt",
                "prev",
                "decision",
                "gain",
                "price",
                "edge",
                "relative",
                "abnormal",
                "retreat",
                "slope",
                "distance",
                "auc_lift",
                "auc_cancel_drop",
                "y_limit_today",
            ]
        ].copy()
        for key, rows, y in [
            ("fill", train, train.filled),
            ("loss", sold, (sold.net < -0.02).astype(int)),
            ("profit", sold, sold.net.clip(-0.10, 0.10)),
            ("lim", train, train.y_limit_today),
        ]:
            cls = lgb.LGBMRegressor if key == "profit" else lgb.LGBMClassifier
            model = cls(
                n_estimators=65,
                num_leaves=12,
                learning_rate=0.05,
                min_child_samples=150,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=3.0,
                random_state=13,
                n_jobs=5,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
            model.fit(rows[V13_FIELDS], y)
            out[key] = (
                model.predict(g[V13_FIELDS])
                if key == "profit"
                else model.predict_proba(g[V13_FIELDS])[:, 1]
            )
        out["score_lim"] = out.fill * (out.profit - 0.02 * out.loss + 0.015 * out.lim)
        parts.append(out)
        audit.append(
            dict(
                quarter=str(q),
                start=g.dt.min(),
                last=train.known.max(),
                n=len(train),
                filled=int(train.filled.sum()),
                sold=len(sold),
                lim_rate=float(train.y_limit_today.mean()),
            )
        )
    pd.DataFrame(audit).to_csv(OUT / "folds.csv", index=False)
    pred = pd.concat(parts, ignore_index=True)
    pred.to_parquet(OUT / "pred.parquet", index=False)
    return pred


def l2_auction_rank(df):
    """Zero-parameter physical L2 call-auction score (09:15-09:25, strictly < 09:35)."""
    r_imb = df.groupby("dt")["auc_imb_925"].rank(pct=True).fillna(0.5)
    r_vol = df.groupby("dt")["auc_vol_growth"].rank(pct=True).fillna(0.5)
    r_can = (1.0 - df.groupby("dt")["auc_cancel_drop"].rank(pct=True)).fillna(0.5)
    return (r_imb + r_vol + r_can) / 3.0


def build_plans(pred, flags):
    """Construct V12 reference and V13 L2-enhanced signal plans."""
    v9_sig = pd.read_csv(
        DERIVED_DIR / "multi_v9/raw_learned_0.2_signals.csv", dtype={"dt": str}
    )
    active_days = set(v9_sig["dt"].unique())
    v9_base = v9_sig[["ts_code", "dt"]].assign(decision=35)
    v11_late60 = pd.read_csv(v11.OUT / "late60_plan.csv", dtype={"dt": str}).query(
        "decision>35"
    )[["ts_code", "dt", "decision"]]

    cand = pd.read_parquet(DERIVED_DIR / "multi_v9/candidates.parquet")
    cand["dt"] = cand["dt"].astype(str)
    auc = pd.read_parquet(AUCTION_FEAT)
    c = cand[cand["dt"].isin(active_days)].merge(auc, on=["ts_code", "dt"], how="left")
    c["learned_r"] = c.groupby("dt")["learned"].rank(pct=True)
    c["v9_score"] = 0.8 * c["leader"] + 0.2 * c["learned_r"]
    c["l2_score"] = l2_auction_rank(c)

    # V13 widened 10:00 confirmed breakout (2%-6%, L2 cancel-drop <= 3%, scored by score_lim)
    hot_wide = pred[
        pred.gain.between(0.02, 0.06) & pred.abnormal.ge(1.5) & pred.retreat.ge(-0.01)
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
    p_wide60 = (
        mom_wide.sort_values(
            ["dt", "decision", "score_lim", "ts_code"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates("dt")[["ts_code", "dt", "decision"]]
    )

    plans = {"v12_ref": pd.concat([v9_base, v11_late60]).drop_duplicates("dt")}
    for w_l2 in (0.15, 0.20, 0.25):
        tag = f"v13_l2_{int(w_l2 * 100)}"
        c[tag] = (1.0 - w_l2) * c["v9_score"] + w_l2 * c["l2_score"]
        morn = (
            c.sort_values(["dt", tag, "ts_code"], ascending=[True, False, True])
            .drop_duplicates("dt")[["ts_code", "dt"]]
            .assign(decision=35)
        )
        plans[tag] = pd.concat([morn, p_wide60]).drop_duplicates("dt")
    return plans


def run():
    OUT.mkdir(exist_ok=True)
    x = build_dataset() if not (OUT / "training.parquet").exists() else pd.read_parquet(OUT / "training.parquet")
    pred = walk_v13(x) if not (OUT / "pred.parquet").exists() else pd.read_parquet(OUT / "pred.parquet")

    env, base, b, _ = v8.pf.prepare()
    days = env[0]
    flags = v8.regimes()
    plans = build_plans(pred, flags)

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

    # 1. Exact apples-to-apples (30%/20%) + risk-matched scaling (35%/25% and 40%/25%)
    configs = [
        ("v12_ref", "v12_ref", 0.30, 0.20),
        ("v13_l2_15", "v13_l2_15", 0.30, 0.20),
        ("v13_l2_20", "v13_l2_20", 0.30, 0.20),
        ("v13_l2_25", "v13_l2_25", 0.30, 0.20),
        ("v13_l2_15_35_25", "v13_l2_15", 0.35, 0.25),
        ("v13_l2_20_35_25", "v13_l2_20", 0.35, 0.25),
        ("v13_l2_25_35_25", "v13_l2_25", 0.35, 0.25),
        ("v13_l2_15_40_25", "v13_l2_15", 0.40, 0.25),
        ("v13_l2_25_40_25", "v13_l2_25", 0.40, 0.25),
    ]
    for name, pkey, w, late in configs:
        plan = plans[pkey]
        plan[["ts_code", "dt", "decision"]].to_csv(OUT / f"{name}_plan.csv", index=False)
        pnl = sim(name, plan, w=w, late=late, save=True)
        sim(f"{name}_stress", plan, w=w, late=late, policy=stress, save=True)
        for num in (1, 3, 5):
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

    ref_nav = nav("v12_ref")
    lines = [
        "# 猎龙台 V13 · L2 集合竞价动态增强与收益稳定性复盘",
        "",
        "2025-07-01 至 2026-12-25，5 万元纯股票账户，与 V12 引擎、费用及压力场景（延迟 1 分钟、参与率 0.1%、滑点 0.3%）完全同口径。",
        "",
        "## 一、核心方案对比",
        "",
        "| 方案 | 累计收益 | 最大回撤 | 收益/回撤 | 压力收益 | 25下 | 26上 | 26下 | 平仓 | 盈利月 | 去前三笔 | 去前五笔 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        r = z.loc[k]
        calmar = r.ret / max(1e-6, abs(r.dd))
        lines.append(
            f"| {k} | {r.ret:.2%} | {r.dd:.2%} | {calmar:.2f}x | {z.loc[k+'_stress','ret']:.2%} | "
            f"{r.h1:.2%} | {r.h2:.2%} | {r.h3:.2%} | {r.n:.0f} | {r.positive:.0f} | "
            f"{z.loc[k+'_omit3','ret']:.2%} | {z.loc[k+'_omit5','ret']:.2%} |"
        )
    lines += [
        "",
        "## 二、专项压力与跨期重启检验",
        "",
        "| 方案 | 延迟1分 | 流动性下降 | 滑点上升 | 高买低卖 | 2026年初重启 | 2026年7月重启 | 相对V12收益差95%区间 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        lo, _, hi = block_delta(ref_nav, nav(k)) if k != "v12_ref" else (0.0, 0.0, 0.0)
        vals = [
            z.loc[f"{k}_{tag}", "ret"]
            for tag in ("delay", "thin", "slip", "adverse", "20260101", "20260701")
        ]
        lines.append(
            f"| {k} | "
            + " | ".join(f"{v:.2%}" for v in vals)
            + f" | {lo:+.2%} 至 {hi:+.2%} |"
        )
    (OUT / "竞价增强复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
