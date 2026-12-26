# -*- coding: utf-8 -*-
"""P1 真实撮合回测引擎（真尺子：真实涨跌停价 + 1 分钟 K 线 VWAP + 小资金成本）。

验证窗口：2024-07-29 ~ 2026-12-25（沪深主板完整 29 个月 1 分钟 K 线，含 2024“924”行情）
严格防未来函数与可成交偏差：
  - T 日盘后生成信号（首板捉妖 v0.1 / v0.2 Top-K、二板定龙头、全首板基准）
  - T+1 日用 stk_mins 的 09:31~09:35 分钟线计算真实 VWAP 买入价（+ 滑点 0.1%）
    * 若 T+1 停牌或 09:31~09:35 最低价仍封死涨停板(>= up_limit - 0.01)，记为买不到(blocked_lu)
  - 卖出严格遵守 T+1 与跌停顺延：
    * E1_next_open: T+2 日 09:31~09:35 VWAP 卖出（跌停锁死顺延至下一可卖日）
    * E2_break_board: 只要收盘封死涨停继续持有吃连板，断板次日 09:31~09:35 VWAP 卖出
  - 成本：佣金万 2.5（最低 5 元，按单笔 10,000 元预算计）+ 过户费万 0.1 + 卖出印花税万 5
  - 输出：data/derived/backtest_1m_baseline.md + backtest_1m_baseline.json
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from dh.candidates.pools import add_first_board_rank, add_pool_flags, load_pool_features
from dh.data.duck import DERIVED_DIR, connect, src

START_BT = "20240729"
END_BT = "20261224"
SLIP = 0.001
COMM_RATE = 0.00025
MIN_COMM = 5.0
TRANSFER_RATE = 0.00001
STAMP_TAX = 0.0005
BUDGET_PER_TRADE = 10000.0  # 5万账户分5仓，单笔约1万元（真实体现最低5元佣金）


def round_trip_fee_pct(buy_amt: float, sell_amt: float) -> float:
    b_fee = max(MIN_COMM, buy_amt * COMM_RATE) + buy_amt * TRANSFER_RATE
    s_fee = max(MIN_COMM, sell_amt * COMM_RATE) + sell_amt * TRANSFER_RATE + sell_amt * STAMP_TAX
    return (b_fee + s_fee) / max(buy_amt, 1.0)


def build_open_vwap_cache(con) -> pd.DataFrame:
    """从 E:\\tigerboard_data\\parquet\\stk_mins 一次性提取全部主板股票每日 09:31~09:35 开盘 VWAP、最低价、最高价。"""
    cache_path = DERIVED_DIR / "open_vwap_202407_202612.parquet"
    if cache_path.is_file():
        print(f"[backtest] Loading cached open VWAP: {cache_path}")
        return pd.read_parquet(cache_path)

    t0 = time.time()
    print("[backtest] Extracting 09:31-09:35 VWAP from 29m stk_mins (DuckDB)...")
    sql = f"""
    SELECT
        ts_code,
        strftime(CAST(trade_time AS TIMESTAMP), '%Y%m%d') AS trade_date,
        SUM(amount) AS sum_amt,
        SUM(vol) AS sum_vol,
        MIN(low) AS min_low,
        MAX(high) AS max_high,
        MIN(open) AS first_open,
        COUNT(*) AS n_bars
    FROM {src('stk_mins')}
    WHERE strftime(CAST(trade_time AS TIMESTAMP), '%H:%M') BETWEEN '09:31' AND '09:35'
      AND (ts_code LIKE '60%.SH' OR ts_code LIKE '00%.SZ')
      AND vol > 0 AND amount > 0
    GROUP BY ts_code, trade_date
    """
    vwap_df = con.execute(sql).fetch_df()
    vwap_df["open_vwap"] = vwap_df["sum_amt"] / vwap_df["sum_vol"]
    # Sanity check: amount in yuan, vol in shares => open_vwap near first_open
    ratio = vwap_df["open_vwap"] / vwap_df["first_open"].replace(0, np.nan)
    bad = ratio.notna() & ((ratio < 0.85) | (ratio > 1.15))
    if bad.any():
        # If vol was in lots (100 shares), adjust
        med = float(ratio.median())
        if 80 < med < 120:
            vwap_df["open_vwap"] = vwap_df["open_vwap"] / 100.0
        else:
            vwap_df.loc[bad, "open_vwap"] = np.nan
    vwap_df = vwap_df[["ts_code", "trade_date", "open_vwap", "min_low", "max_high", "first_open", "n_bars"]].copy()
    vwap_df.to_parquet(cache_path, index=False, compression="zstd")
    print(f"[backtest] Cached {len(vwap_df):,} open VWAP rows in {time.time()-t0:.1f}s -> {cache_path}")
    return vwap_df


def run_backtest() -> dict:
    t0 = time.time()
    con = connect(threads=8)

    vwap = build_open_vwap_cache(con)

    # Trade calendar index
    cal = con.execute(
        f"SELECT cal_date FROM {src('trade_cal')} WHERE exchange='SSE' AND is_open=1 AND cal_date >= '20240701' ORDER BY cal_date"
    ).fetch_df()["cal_date"].astype(str).tolist()
    cal_idx = {d: i for i, d in enumerate(cal)}

    # Daily + stk_limit + adj_factor for accurate exit & limit checks
    mkt = con.execute(f"""
        SELECT d.ts_code, d.trade_date, d.open, d.high, d.low, d.close, d.pre_close,
               l.up_limit, l.down_limit, a.adj_factor
        FROM {src('daily')} d
        LEFT JOIN {src('stk_limit')} l ON l.ts_code = d.ts_code AND l.trade_date = d.trade_date
        LEFT JOIN {src('adj_factor')} a ON a.ts_code = d.ts_code AND a.trade_date = d.trade_date
        WHERE d.trade_date >= '20240725'
          AND (d.ts_code LIKE '60%.SH' OR d.ts_code LIKE '00%.SZ')
    """).fetch_df()
    mkt = mkt.merge(vwap, on=["ts_code", "trade_date"], how="left")
    mkt["d_idx"] = mkt["trade_date"].map(cal_idx)
    mkt = mkt.dropna(subset=["d_idx"]).copy()
    mkt["d_idx"] = mkt["d_idx"].astype(int)
    mkt["is_lu_close"] = mkt["close"] >= (mkt["up_limit"] - 0.015)
    mkt["is_ld_open"] = mkt["open"] <= (mkt["down_limit"] + 0.015)
    mkt["blocked_lu_buy"] = (
        mkt["open_vwap"].notna() & (mkt["min_low"] >= (mkt["up_limit"] - 0.015))
    ) | (mkt["open_vwap"].isna() & (mkt["open"] >= (mkt["up_limit"] - 0.015)) & (mkt["low"] >= (mkt["up_limit"] - 0.015)))
    mkt["blocked_ld_sell"] = (
        mkt["open_vwap"].notna() & (mkt["max_high"] <= (mkt["down_limit"] + 0.015))
    ) | (mkt["open_vwap"].isna() & (mkt["open"] <= (mkt["down_limit"] + 0.015)) & (mkt["high"] <= (mkt["down_limit"] + 0.015)))

    # Fast lookup dict keyed by (ts_code, d_idx)
    lookup = {}
    for row in mkt.itertuples(index=False):
        lookup[(row.ts_code, row.d_idx)] = (
            row.open, row.close, row.up_limit, row.down_limit,
            row.adj_factor, row.open_vwap, row.is_lu_close,
            row.blocked_lu_buy, row.blocked_ld_sell, row.trade_date
        )

    # Candidate signals (T day post-close)
    ev = add_first_board_rank(add_pool_flags(load_pool_features()))
    ev = ev[(ev["trade_date"] >= START_BT) & (ev["trade_date"] <= END_BT) & (ev["market"] == "主板") & (~ev["is_st"])].copy()

    # Load regime labels if present
    reg_path = DERIVED_DIR / "regime_daily.parquet"
    if reg_path.is_file():
        reg = pd.read_parquet(reg_path)
        reg_col = next((c for c in ("regime", "state", "phase", "cycle") if c in reg.columns), None)
        if reg_col:
            ev = ev.merge(reg[["trade_date", reg_col]].rename(columns={reg_col: "regime_state"}), on="trade_date", how="left")
    if "regime_state" not in ev.columns:
        ev["regime_state"] = "unknown"

    strategies = {
        "all_first_board": ev[(ev["limit_type"] == "U") & (ev["limit_times"] == 1)],
        "fb_v1_top5": ev[(ev["limit_type"] == "U") & (ev["limit_times"] == 1) & (ev["fb_rank"] <= 5)],
        "fb_v1_top10": ev[(ev["limit_type"] == "U") & (ev["limit_times"] == 1) & (ev["fb_rank"] <= 10)],
        "fb_v1_top20": ev[(ev["limit_type"] == "U") & (ev["limit_times"] == 1) & (ev["fb_rank"] <= 20)],
        "fb_v2_top5": ev[(ev["limit_type"] == "U") & (ev["limit_times"] == 1) & (ev["fb_rank_v2"] <= 5)],
        "fb_v2_top10": ev[(ev["limit_type"] == "U") & (ev["limit_times"] == 1) & (ev["fb_rank_v2"] <= 10)],
        "fb_pool_1": ev[ev["fb_pool_1"].fillna(False)],
        "fb_pool_2": ev[ev["fb_pool_2"].fillna(False)],
        "fb_pool_3": ev[ev["fb_pool_3"].fillna(False)],
        "second_board_all": ev[(ev["limit_type"] == "U") & (ev["limit_times"] == 2)],
        "second_board_pool1": ev[ev["sb_pool_1"].fillna(False)],
    }

    def simulate(sub_df: pd.DataFrame, exit_mode: str = "E2_break_board"):
        recs = []
        for row in sub_df.itertuples(index=False):
            di = cal_idx.get(row.trade_date)
            if di is None:
                continue
            buy_bar = lookup.get((row.ts_code, di + 1))
            if buy_bar is None:
                recs.append({"trade_date": row.trade_date, "ts_code": row.ts_code, "regime": row.regime_state, "status": "no_next_day", "net_ret": np.nan, "buy_lu": False, "close_lu_t1": False})
                continue
            b_open, b_close, b_ul, b_dl, b_adj, b_vwap, b_is_lu_c, b_blk_buy, _, b_date = buy_bar
            if b_blk_buy:
                recs.append({"trade_date": row.trade_date, "ts_code": row.ts_code, "regime": row.regime_state, "status": "blocked_lu", "net_ret": np.nan, "buy_lu": True, "close_lu_t1": bool(b_is_lu_c)})
                continue
            if not (b_vwap is not None and np.isfinite(b_vwap) and b_vwap > 0):
                # Fallback flag as missing minute
                recs.append({"trade_date": row.trade_date, "ts_code": row.ts_code, "regime": row.regime_state, "status": "missing_min", "net_ret": np.nan, "buy_lu": False, "close_lu_t1": bool(b_is_lu_c)})
                continue
            buy_px = b_vwap * (1.0 + SLIP)
            if b_ul and buy_px > b_ul:
                buy_px = b_ul

            # Determine sell day
            sell_di = di + 2
            if exit_mode == "E2_break_board":
                # If T+1 closed limit up, hold until day after first non-LU close (cap 15 days)
                cur = di + 1
                while cur < di + 15:
                    cb = lookup.get((row.ts_code, cur))
                    if cb is None or not cb[6]:  # not is_lu_close
                        sell_di = cur + 1
                        break
                    cur += 1
                    sell_di = cur + 1

            # Roll forward if limit-down locked or suspended on sell day
            sold = False
            sell_px = np.nan
            s_adj = b_adj
            for off in range(10):
                sb = lookup.get((row.ts_code, sell_di + off))
                if sb is None:
                    continue
                s_open, s_close, s_ul, s_dl, adj, s_vwap, _, _, s_blk_sell, _ = sb
                if s_blk_sell:
                    continue
                px = s_vwap if (s_vwap is not None and np.isfinite(s_vwap) and s_vwap > 0) else s_open
                if not (px is not None and np.isfinite(px) and px > 0):
                    continue
                sell_px = px * (1.0 - SLIP)
                if s_dl and sell_px < s_dl:
                    sell_px = s_dl
                s_adj = adj if (adj and adj > 0) else b_adj
                sold = True
                break

            if not sold:
                recs.append({"trade_date": row.trade_date, "ts_code": row.ts_code, "regime": row.regime_state, "status": "unsettled_sell", "net_ret": np.nan, "buy_lu": False, "close_lu_t1": bool(b_is_lu_c)})
                continue

            adj_ratio = (s_adj / b_adj) if (b_adj and s_adj and b_adj > 0) else 1.0
            gross_ret = (sell_px * adj_ratio) / buy_px - 1.0
            fee_pct = round_trip_fee_pct(BUDGET_PER_TRADE, BUDGET_PER_TRADE * (1.0 + gross_ret))
            net_ret = gross_ret - fee_pct
            recs.append({
                "trade_date": row.trade_date, "ts_code": row.ts_code, "regime": row.regime_state,
                "status": "filled", "net_ret": net_ret, "gross_ret": gross_ret,
                "close_lu_t1": bool(b_is_lu_c), "buy_lu": False,
                "big_loss": bool(net_ret <= -0.05),
                "win": bool(net_ret > 0),
                "hold_days": sell_di - (di + 1),
            })
        return pd.DataFrame(recs)

    summary = []
    regime_breakdown = {}
    for name, sdf in strategies.items():
        for em in ("E1_next_open", "E2_break_board"):
            tr = simulate(sdf, exit_mode=em)
            if tr.empty:
                continue
            n_sig = len(tr)
            n_blk = int((tr["status"] == "blocked_lu").sum())
            n_fill = int((tr["status"] == "filled").sum())
            fill_df = tr[tr["status"] == "filled"]
            fill_rate = n_fill / max(n_sig, 1)
            blk_rate = n_blk / max(n_sig, 1)
            if n_fill > 0:
                avg_net = float(fill_df["net_ret"].mean())
                med_net = float(fill_df["net_ret"].median())
                win_rate = float(fill_df["win"].mean())
                lu_rate_fill = float(fill_df["close_lu_t1"].mean())
                big_loss_rate = float(fill_df["big_loss"].mean())
                p5 = float(np.percentile(fill_df["net_ret"], 5))
            else:
                avg_net = med_net = win_rate = lu_rate_fill = big_loss_rate = p5 = np.nan
            summary.append({
                "strategy": name, "exit": em, "signals": n_sig, "filled": n_fill,
                "fill_rate": round(fill_rate, 4), "blocked_lu_rate": round(blk_rate, 4),
                "t1_close_lu_rate": round(lu_rate_fill, 4) if np.isfinite(lu_rate_fill) else None,
                "win_rate": round(win_rate, 4) if np.isfinite(win_rate) else None,
                "avg_net_ret": round(avg_net, 5) if np.isfinite(avg_net) else None,
                "med_net_ret": round(med_net, 5) if np.isfinite(med_net) else None,
                "big_loss_5pct_rate": round(big_loss_rate, 4) if np.isfinite(big_loss_rate) else None,
                "worst_p5": round(p5, 4) if np.isfinite(p5) else None,
            })
            if name in ("fb_v1_top5", "fb_v2_top5", "fb_pool_3", "second_board_pool1") and em == "E2_break_board":
                rb = {}
                for rg, gg in fill_df.groupby("regime"):
                    rb[str(rg)] = {
                        "n": int(len(gg)),
                        "avg_net": round(float(gg["net_ret"].mean()), 5),
                        "win_rate": round(float(gg["win"].mean()), 4),
                        "lu_rate": round(float(gg["close_lu_t1"].mean()), 4),
                    }
                regime_breakdown[name] = rb

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "window": [START_BT, END_BT],
        "elapsed_s": round(time.time() - t0, 1),
        "summary": summary,
        "regime_breakdown_E2": regime_breakdown,
    }
    (DERIVED_DIR / "backtest_1m_baseline.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# P1 规则基线真实撮合回测报告（真尺子）",
        "",
        f"- 生成时间：{out['generated_at']}（耗时 {out['elapsed_s']}s）",
        f"- 回测窗口：`{START_BT} ~ {END_BT}`（沪深主板 **29 个月真实 1 分钟 K 线**，含 2024“924”行情）",
        f"- 成交口径：`T+1` `09:31~09:35` 真实 VWAP + 滑点 `0.1%`；剔除开盘封死一字板；跌停锁死顺延卖出；单笔 `1 万元` 计最低 5 元佣金 + 过户费 + 卖出印花税 0.05%",
        "",
        "## 一、全策略总对比",
        "",
        "| 策略 | 退出规则 | 信号数 | 可成交 | 可买率 | 一字买不到 | T+1封板率 | 胜率 | 均值净收益 | 中位净收益 | 大面率(≤-5%) | P5尾部 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        def f_pct(v): return f"{v*100:.2f}%" if v is not None else "-"
        def f_spct(v): return f"{v*100:+.2f}%" if v is not None else "-"
        lines.append(
            f"| `{r['strategy']}` | `{r['exit']}` | {r['signals']:,} | {r['filled']:,} | "
            f"{f_pct(r['fill_rate'])} | {f_pct(r['blocked_lu_rate'])} | {f_pct(r['t1_close_lu_rate'])} | "
            f"{f_pct(r['win_rate'])} | **{f_spct(r['avg_net_ret'])}** | {f_spct(r['med_net_ret'])} | "
            f"{f_pct(r['big_loss_5pct_rate'])} | {f_spct(r['worst_p5'])} |"
        )
    if regime_breakdown:
        lines += ["", "## 二、按情绪周期分层（E2 断板卖出）", ""]
        for strat, rmap in regime_breakdown.items():
            lines.append(f"### `{strat}`")
            lines += ["| 情绪周期 | 成交笔数 | T+1封板率 | 胜率 | 均值净收益 |", "|---|---:|---:|---:|---:|"]
            for rg, v in sorted(rmap.items()):
                lines.append(f"| {rg} | {v['n']} | {v['lu_rate']*100:.2f}% | {v['win_rate']*100:.2f}% | **{v['avg_net']*100:+.2f}%** |")
            lines.append("")

    rep = DERIVED_DIR / "backtest_1m_baseline.md"
    rep.write_text("\n".join(lines), encoding="utf-8")
    print(f"[backtest] Wrote {rep} in {out['elapsed_s']}s")
    return out


if __name__ == "__main__":
    run_backtest()
