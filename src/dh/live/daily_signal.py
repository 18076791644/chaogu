"""Production Daily Signal, Minefield Veto, L2 Auction Diagnostics & Risk Dashboard."""

import argparse
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from dh.data.duck import src, DERIVED_DIR
from dh.research import leader_v13 as v13, leader_v14 as v14, leader_v15 as v15, leader_v16 as v16

LIVE_OUT = DERIVED_DIR / "live_signals"


def compute_position_size(capital: float, budget_frac: float, price: float, drawdown: float = 0.0) -> tuple[int, float]:
    """Return (integer 100-share lots, estimated cost) applying -7%/-11% account DD brake."""
    if not np.isfinite(price) or price <= 0 or capital <= 0 or budget_frac <= 0:
        return 0, 0.0
    mult = 0.25 if drawdown <= -0.11 else (0.50 if drawdown <= -0.07 else 1.0)
    target = capital * budget_frac * mult
    qty = int(target // (price * 100.0)) * 100
    if qty < 100:
        return 0, 0.0
    return qty, round(qty * price, 2)


def veto_reasons(row) -> list[str]:
    """Return human-readable list of triggered point-in-time minefield vetoes."""
    reasons = []
    if getattr(row, "in_alert", 0) >= 1:
        reasons.append("交易所重点监控")
    if getattr(row, "recent_high_shock", 0) >= 1:
        reasons.append("10日内严重异动")
    if (getattr(row, "unlock_14d_ratio", 0.0) or 0.0) >= 2.0:
        reasons.append(f"14日内解禁{row.unlock_14d_ratio:.1f}%")
    if getattr(row, "recent_reduce", 0) >= 1:
        reasons.append("20日内大股东减持")
    if (getattr(row, "block_min_disc", 0.0) or 0.0) < -0.05:
        reasons.append(f"10日内大宗折价{row.block_min_disc*100:.1f}%")
    return reasons


def generate_daily_plan(
    dt: str | None = None,
    capital: float = 50000.0,
    drawdown: float = 0.0,
    top_n: int = 10,
) -> Path:
    """Generate daily production action plan (Markdown + CSV) for a given trading date."""
    LIVE_OUT.mkdir(parents=True, exist_ok=True)
    reg = v16.load_regime_with_macd()
    if dt is None:
        dt = str(reg.index.max())
    if dt not in reg.index:
        raise ValueError(f"Date {dt} not found in regime_29m.parquet (latest: {reg.index.max()})")

    r_day = reg.loc[dt]

    # Load V9 candidates + L2 auction + V14 minefield & chip support
    cand = pd.read_parquet(DERIVED_DIR / "multi_v9/candidates.parquet")
    cand["dt"] = cand["dt"].astype(str)
    day_cand = cand[cand["dt"] == dt].copy()

    auc = pd.read_parquet(v13.AUCTION_FEAT)
    day_auc = auc[auc["dt"] == dt][
        ["ts_code", "auc_lift", "auc_cancel_drop", "auc_imb_925", "auc_vol_growth"]
    ]
    rc = pd.read_parquet(v14.RISK_CHIPS)
    day_rc = rc[rc["dt"] == dt].drop(columns=["dt"])

    if len(day_cand) > 0:
        day_cand = day_cand.merge(day_auc, on="ts_code", how="left").merge(day_rc, on="ts_code", how="left")
        day_cand["learned_r"] = day_cand["learned"].rank(pct=True)
        day_cand["v9_score"] = 0.8 * day_cand["leader"] + 0.2 * day_cand["learned_r"]
        day_cand["veto_list"] = [veto_reasons(r) for r in day_cand.itertuples()]
        day_cand["is_clean"] = [len(v) == 0 for v in day_cand["veto_list"]]
        day_cand = day_cand.sort_values(["is_clean", "v9_score", "ts_code"], ascending=[False, False, True])

    # Load stock names from stock_basic
    c = duckdb.connect()
    names = dict(
        c.execute(f"SELECT ts_code, name FROM {src('stock_basic')}").fetchall()
    )

    # Determine market risk advice
    reg_score = int(r_day["reg_score"])
    bull_macd = bool(r_day["bull_macd"])
    if reg_score >= 5:
        regime_tag = "强势共振 (5/5) — 正常满额进攻 (早盘30% / 突破20%)"
    elif bull_macd and reg_score >= 3:
        regime_tag = f"多头可控 ({reg_score}/5) — 正常执行 V17 排雷主引擎 (早盘30% / 突破20%)"
    elif bull_macd:
        regime_tag = f"多头分歧 ({reg_score}/5) — 轻仓试探，严控单笔风险"
    else:
        regime_tag = f"非多头/震荡防守 ({reg_score}/5) — 早盘趋势腿默认空仓，仅观察"

    dd_note = "正常 (1.0x)" if drawdown > -0.07 else ("回撤预警 (-7%, 0.5x半仓)" if drawdown > -0.11 else "深回撤保护 (-11%, 0.25x)")

    lines = [
        f"# 猎龙台 V17 每日实盘执行单 · {dt}",
        "",
        "## 一、大盘与快节奏情绪仪表盘（严格 t-1 数据）",
        "",
        f"- **综合结论**：{regime_tag}",
        f"- **账户资金 / 当前回撤刹车**：¥{capital:,.0f} / {drawdown:.2%} → **{dd_note}**",
        f"- **上证多头+MACD (`bull_macd`)**：{'✅ 是' if bull_macd else '⛔ 否'}（距20日高点 `{r_day['dd_from_20h']*100:+.2f}%`）",
        f"- **短线情绪**：5日封板率 `{r_day['seal_5d']*100:.1f}%`（阈值≥70%） · 5日跌停均值 `{r_day['n_dn_5d']:.1f}` 家（阈值≤15）",
        f"- **隔夜外盘**：美股 `{r_day['us_ret']:+.2f}%` · 恒指 `{r_day['hsi_ret']:+.2f}%` · 5项得分 **`{reg_score} / 5`**",
        "",
        "## 二、早盘 09:35 候选清单（V17 排雷主引擎 + L2 竞价盘口诊断）",
        "",
    ]

    if len(day_cand) == 0:
        lines.append("_当日无满足基础流动性与趋势条件的早盘候选。_")
    else:
        lines += [
            "| 排名 | 代码 | 名称 | 现价 | 09:35涨幅 | V9分 | 排雷状态 | 下方5%筹码 | L2买盘失衡 | L2撤单回落 | 建议股数 | 限价上限 | -3%止损 | +15%止盈 |",
            "|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        show = day_cand.head(top_n)
        for idx, r in enumerate(show.itertuples(), 1):
            nm = names.get(r.ts_code, "")
            status = "✅ 通过" if r.is_clean else "⛔ " + "/".join(r.veto_list)
            qty, _ = compute_position_size(capital, 0.30 if (bull_macd and r.is_clean and idx == 1) else 0.0, r.px, drawdown)
            cap = round(r.px * 1.01, 2)
            sl = round(r.px * 0.97, 2)
            tp = round(r.px * 1.15, 2)
            sup = f"{r.support_5:.1f}%" if pd.notna(getattr(r, "support_5", np.nan)) else "—"
            imb = f"{r.auc_imb_925:+.2f}" if pd.notna(getattr(r, "auc_imb_925", np.nan)) else "—"
            can = f"{r.auc_cancel_drop*100:+.2f}%" if pd.notna(getattr(r, "auc_cancel_drop", np.nan)) else "—"
            lines.append(
                f"| {idx} | `{r.ts_code}` | {nm} | {r.px:.2f} | {r.gain*100:+.2f}% | {r.v9_score:.3f} | {status} | {sup} | {imb} | {can} | {qty} | {cap:.2f} | {sl:.2f} | {tp:.2f} |"
            )
        show.drop(columns=["veto_list"]).to_csv(LIVE_OUT / f"{dt}_candidates.csv", index=False)

    lines += [
        "",
        "## 三、风控执行铁律",
        "",
        "1. **买单窗口**：09:36–09:40 限价（`min(涨停价-0.01, 09:35现价×1.01)`），封死涨停绝不追单。",
        "2. **退出纪律**：未封板且收盘浮亏 ≥3% 或浮盈 ≥15%，次日开盘止损/止盈；封板续持；最迟第 3 个交易日开盘退出。",
        "3. **盘口复核**：若 L2 撤单回落 >3% 且买盘失衡为负，谨慎人工复核避免诱多陷阱。",
    ]

    md_path = LIVE_OUT / f"{dt}_action_plan.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return md_path


def main():
    parser = argparse.ArgumentParser(description="Generate V17 daily trading action plan.")
    parser.add_argument("--date", type=str, default=None, help="Trading date YYYYMMDD (default: latest)")
    parser.add_argument("--capital", type=float, default=50000.0, help="Account capital in RMB")
    parser.add_argument("--drawdown", type=float, default=0.0, help="Current account drawdown (e.g. -0.05)")
    parser.add_argument("--top", type=int, default=10, help="Number of candidates to display")
    args = parser.parse_args()
    path = generate_daily_plan(args.date, args.capital, args.drawdown, args.top)
    print(path.read_text(encoding="utf8"))
    print(f"Saved -> {path}")


if __name__ == "__main__":
    main()
