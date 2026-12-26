# -*- coding: utf-8 -*-
"""妖股召回测试（P1）。

问题：2020 年以来主板 4 连板以上的妖股，在它启动第 1 板 / 第 2 板那天，
我们的候选池（首板捉妖池 / 二板定龙头池）能不能抓到？

口径：
  - 妖股 = 主板、连续涨停（limit_times 从 1 递增）最高 >= 4 板的涨停段，且启动日 >= 2020-01-01
  - 第 1 板召回 = 妖股启动日（limit_times=1 那一行）当天盘后，是否进入「首板捉妖池」
      （进池 -> 次日可参与第 2 板）
  - 第 2 板召回 = 妖股第 2 板那天（limit_times=2 那一行）盘后，是否进入「二板定龙头池」
      （进池 -> 次日可参与第 3 板）
  - 输出四层漏斗 pool_0 -> pool_1 -> pool_2 -> pool_3 的召回率、日均候选数
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from dh.candidates.pools import POOL_LEVELS, add_pool_flags, add_first_board_rank, load_pool_features
from dh.data.duck import DERIVED_DIR

MIN_BOARDS = 4
START_DATE = "20200101"


def extract_monster_streaks(u: pd.DataFrame, min_boards: int = MIN_BOARDS,
                            start: str = START_DATE) -> pd.DataFrame:
    """从主板 U 行里找连板段，返回最高 >= min_boards 且启动日 >= start 的妖股段。"""
    u = u.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    u = u.assign(
        new_streak=(u["limit_times"] == 1) | (u["ts_code"] != u["ts_code"].shift()),
    )
    u["streak_id"] = u["new_streak"].cumsum()
    g = u.groupby("streak_id")
    streak = g.agg(
        ts_code=("ts_code", "first"),
        name=("name", "first"),
        start_date=("trade_date", "first"),
        max_boards=("limit_times", "max"),
        n_boards=("trade_date", "count"),
    ).reset_index()
    streak = streak[(streak["start_date"] >= start) & (streak["max_boards"] >= min_boards)]
    return streak


def run_recall_test(save: bool = True) -> dict:
    df = add_first_board_rank(add_pool_flags(load_pool_features()))
    u = df[(df["limit_type"] == "U") & (df["market"] == "主板") & ~df["is_st"]].copy()
    u = u.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    u["new_streak"] = (u["limit_times"] == 1) | (u["ts_code"] != u["ts_code"].shift())
    u["streak_id"] = u["new_streak"].cumsum()

    monster = extract_monster_streaks(u)

    t1 = u[u["limit_times"] == 1].merge(monster[["streak_id", "max_boards"]], on="streak_id", how="inner")
    t2 = (
        u[u["limit_times"] == 2]
        .merge(monster[["streak_id", "max_boards"]], on="streak_id", how="inner")
        .drop_duplicates("streak_id")
    )
    n_monster = len(monster)

    all_fb = u[(u["limit_times"] == 1) & (u["trade_date"] >= START_DATE)]
    base_rate = n_monster / max(len(all_fb), 1)

    n_days = int(df["trade_date"].nunique())
    result: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "window": [START_DATE, str(df["trade_date"].max())],
        "min_boards": MIN_BOARDS,
        "n_monster_streaks": int(n_monster),
        "n_all_first_boards": int(len(all_fb)),
        "base_rate": round(base_rate, 4),
        "n_trade_days": n_days,
        "by_year": monster["start_date"].str[:4].value_counts().sort_index().to_dict(),
        "first_board": {},
        "second_board": {},
    }

    for lvl in POOL_LEVELS:
        r1 = int(t1[f"fb_{lvl}"].fillna(False).sum())
        r2 = int(t2[f"sb_{lvl}"].fillna(False).sum())
        c1 = int(df[f"fb_{lvl}"].fillna(False).sum())
        c2 = int(df[f"sb_{lvl}"].fillna(False).sum())
        result["first_board"][lvl] = {
            "hits": r1,
            "recall": round(r1 / max(n_monster, 1), 4),
            "avg_candidates_per_day": round(c1 / max(n_days, 1), 1),
        }
        result["second_board"][lvl] = {
            "hits": r2,
            "recall": round(r2 / max(n_monster, 1), 4),
            "avg_candidates_per_day": round(c2 / max(n_days, 1), 1),
        }

    # 逐年级召回（最终层 pool_3）
    t1y = t1.assign(year=t1["trade_date"].str[:4])
    by_year = {}
    for y, gg in t1y.groupby("year"):
        by_year[y] = {
            "n": int(len(gg)),
            "recall_1": round(float(gg["fb_pool_3"].fillna(False).mean()), 3),
        }
    result["recall_by_year_pool3"] = by_year

    # ---- 评分排序：每日 Top-K 召回（v0.1 与 v0.2 首板捉妖评分对比，覆盖全部主板首板）----
    fb = u[(u["limit_times"] == 1) & (u["trade_date"] >= START_DATE)].copy()
    fb["is_monster_t1"] = fb["streak_id"].isin(monster["streak_id"])
    topk = {}
    topk_v2 = {}
    for k in (5, 10, 15, 20, 30, 40):
        hit = int(((fb["fb_rank"] <= k) & fb["is_monster_t1"]).sum())
        topk[str(k)] = {"hits": hit, "recall": round(hit / max(n_monster, 1), 4)}
        hit2 = int(((fb["fb_rank_v2"] <= k) & fb["is_monster_t1"]).sum())
        topk_v2[str(k)] = {"hits": hit2, "recall": round(hit2 / max(n_monster, 1), 4)}
    result["score_topk_per_day"] = topk
    result["score_v2_topk_per_day"] = topk_v2
    result["avg_first_boards_per_day"] = round(len(fb) / max(n_days, 1), 1)

    # 漏网案例（最终层 pool_3 没抓到的，最近 20 条）
    miss = t1[~t1["fb_pool_3"].fillna(False)].sort_values("trade_date", ascending=False).head(20)
    result["misses_pool3_latest"] = miss[
        ["trade_date", "ts_code", "name", "first_time_min", "open_times", "fd_ratio",
         "float_mv", "close", "turnover_ratio", "vol_ratio_5d", "winner_rate"]
    ].round(2).to_dict("records")

    if save:
        out_json = DERIVED_DIR / "recall_test.json"
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        monster.to_parquet(DERIVED_DIR / "monster_streaks.parquet", index=False)
        _write_report(result)
    return result


def _write_report(r: dict) -> None:
    lines = [
        "# 妖股召回测试（P1，v0）",
        "",
        f"- 生成时间：{r['generated_at']}",
        f"- 窗口：{r['window'][0]} ~ {r['window'][1]}，主板，连板高度 >= {r['min_boards']} 板",
        f"- 妖股段（4 连板+）：**{r['n_monster_streaks']}** 个；主板首板总数：{r['n_all_first_boards']:,}（基线晋级率 {r['base_rate']:.2%}）",
        f"- 交易日：{r['n_trade_days']}",
        "",
        "| 层级 | 首板池召回 | 首板池日均候选 | 二板池召回 | 二板池日均候选 |",
        "|---|---:|---:|---:|---:|",
    ]
    for lvl in POOL_LEVELS:
        a = r["first_board"][lvl]
        b = r["second_board"][lvl]
        lines.append(
            f"| {lvl} | {a['recall']:.1%} ({a['hits']}/{r['n_monster_streaks']}) | {a['avg_candidates_per_day']} | "
            f"{b['recall']:.1%} ({b['hits']}/{r['n_monster_streaks']}) | {b['avg_candidates_per_day']} |"
        )
    lines += ["", "## 按年（pool_3 首板池召回）", "", "| 年 | 妖股段 | 召回 |", "|---|---:|---:|"]
    for y, v in r["recall_by_year_pool3"].items():
        lines.append(f"| {y} | {v['n']} | {v['recall_1']:.1%} |")
    lines += [
        "",
        f"## 评分排序召回（每日 Top-K，全主板首板日均 {r.get('avg_first_boards_per_day', '?')} 只）",
        "",
        "| 每日 Top-K | v0.1 召回 | v0.2 召回 | 变化 |",
        "|---|---:|---:|---:|",
    ]
    v2_map = r.get("score_v2_topk_per_day", {})
    for k, v in r.get("score_topk_per_day", {}).items():
        v2 = v2_map.get(k)
        if v2:
            diff = (v2["recall"] - v["recall"]) * 100
            lines.append(
                f"| Top {k} | {v['recall']:.1%} ({v['hits']}/{r['n_monster_streaks']}) | "
                f"{v2['recall']:.1%} ({v2['hits']}/{r['n_monster_streaks']}) | {diff:+.2f}pp |"
            )
        else:
            lines.append(f"| Top {k} | {v['recall']:.1%} ({v['hits']}/{r['n_monster_streaks']}) | - | - |")
    lines += ["", "## 漏网案例（pool_3 未抓到，最近 20 条）", ""]
    for m in r["misses_pool3_latest"]:
        lines.append(f"- {m['trade_date']} {m['ts_code']} {m['name']} 首封分钟={m['first_time_min']} 开板={m['open_times']} 封单比={m['fd_ratio']} 流通={m['float_mv']} 收盘={m['close']} 换手={m['turnover_ratio']} 量比={m['vol_ratio_5d']} 获利={m['winner_rate']}")
    (DERIVED_DIR / "recall_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
