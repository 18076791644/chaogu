# -*- coding: utf-8 -*-
"""数据覆盖与质量报告（P0-c）。

逐表输出：文件数、行数、日期起止、重复键（ts_code+trade_date）、大小。
结果写入 data/derived/coverage.json 和 coverage.md。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .duck import DERIVED_DIR, PARQUET_DIR, connect, src

DATE_COLS = ("trade_date", "cal_date", "trade_time", "ann_date", "end_date", "date")
# 做 (ts_code, trade_date) 重复键检查的核心表（stk_mins 太大，跳过）
DUP_CHECK_TABLES = {
    "daily", "adj_factor", "daily_basic", "stk_limit", "stk_auction_o", "stk_auction_c",
    "limit_list_d", "limit_list_ths", "limit_step", "limit_cpt_list", "kpl_list",
    "cyq_perf", "hm_detail", "top_list", "top_inst", "moneyflow", "sw_daily", "ths_daily",
    "stock_st", "suspend_d", "idx_mins",
}


def _columns(con, table: str) -> list[str]:
    return [r[0] for r in con.execute(f"describe select * from {src(table)}").fetchall()]


def build_coverage(tables: list[str] | None = None) -> list[dict]:
    con = connect()
    if tables is None:
        tables = sorted(
            p.name for p in PARQUET_DIR.iterdir()
            if p.is_dir() and any(p.rglob("*.parquet"))
        )
    rows: list[dict] = []
    for t in tables:
        rec: dict = {"table": t}
        try:
            files = list((PARQUET_DIR / t).rglob("*.parquet"))
            rec["files"] = len(files)
            rec["size_mb"] = round(sum(f.stat().st_size for f in files) / 1e6, 1)
            cols = _columns(con, t)
            dc = next((c for c in DATE_COLS if c in cols), None)
            rec["date_col"] = dc
            rec["rows"] = int(con.execute(f"select count(*) from {src(t)}").fetchone()[0])
            if dc:
                lo, hi = con.execute(f"select min({dc}), max({dc}) from {src(t)}").fetchone()
                rec["min_date"], rec["max_date"] = lo, hi
            if t in DUP_CHECK_TABLES and "ts_code" in cols and dc == "trade_date":
                rec["dup_keys"] = int(
                    con.execute(
                        f"select count(*) - count(distinct (ts_code, trade_date)) from {src(t)}"
                    ).fetchone()[0]
                )
        except Exception as exc:  # noqa: BLE001
            rec["error"] = str(exc)[:200]
        rows.append(rec)
    return rows


def write_coverage_report(rows: list[dict], out_dir: Path = DERIVED_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "coverage.json"
    jp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = [
        "# 数据覆盖报告（L0 数据底座）",
        "",
        f"- 生成时间：{datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- 表数量：{len(rows)}",
        "",
        "| 表 | 文件 | 行数 | 起始 | 结束 | 重复键 | 大小MB |",
        "|---|---:|---:|---|---|---:|---:|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['table']} | - | - | - | - | - | - | 错误：{r['error']} |")
            continue
        lines.append(
            f"| {r['table']} | {r.get('files', '')} | {r.get('rows', 0):,} | "
            f"{r.get('min_date', '')} | {r.get('max_date', '')} | "
            f"{r.get('dup_keys', '-')} | {r.get('size_mb', '')} |"
        )
    mp = out_dir / "coverage.md"
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jp, mp
