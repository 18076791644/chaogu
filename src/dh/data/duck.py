# -*- coding: utf-8 -*-
"""L0 数据底座：DuckDB 连接、E 盘 parquet 路径、派生数据落盘。

环境变量覆盖：
  DH_PARQUET_DIR  默认 E:/tigerboard_data/parquet
  DH_DERIVED_DIR  默认 <工程>/data/derived
"""
from __future__ import annotations

import os
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PARQUET_DIR = Path(os.environ.get("DH_PARQUET_DIR", "E:/tigerboard_data/parquet"))
CLEAN_DIR = Path(os.environ.get("DH_CLEAN_DIR", "E:/tigerboard_data/clean"))
DERIVED_DIR = Path(os.environ.get("DH_DERIVED_DIR", str(PROJECT_ROOT / "data" / "derived")))


def connect(threads: int = 8) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    return con


def clean_file(name: str) -> Path:
    return CLEAN_DIR / f"{name}.parquet"


def glob(name: str) -> str:
    """表名 -> 优先 clean 单文件，否则 parquet glob 路径。"""
    cf = clean_file(name)
    if cf.is_file():
        return str(cf).replace("\\", "/")
    return f"{PARQUET_DIR}/{name}/**/*.parquet".replace("\\", "/")


INC_DIR = Path(os.environ.get("DH_INC_DIR", PROJECT_ROOT / "data" / "incremental"))
INCREMENTAL = ("daily", "limit_list_d", "top_list", "top_inst")


def src(name: str) -> str:
    """按整日合并，历史源优先，保留龙虎榜同一股票的多条明细。"""
    base = history(name)
    folder = INC_DIR / "parquet" / name
    if name not in INCREMENTAL or not any(folder.glob("*/*.parquet")):
        return base
    pattern = folder.as_posix().replace("'", "''") + "/*/*.parquet"
    return f"""(select * from {base} union all by name
        select i.* from read_parquet('{pattern}', union_by_name=true) i
        anti join (select distinct trade_date from {base}) h using (trade_date))"""


def history(name: str) -> str:
    """给 SQL 用的 read_parquet 表达式（优先 clean 单文件，提速 10-20x）。"""
    cf = clean_file(name)
    if cf.is_file():
        return f"read_parquet('{str(cf).replace(chr(92), '/')}')"
    return f"read_parquet('{glob(name)}', union_by_name=true)"


def table_exists(name: str) -> bool:
    if clean_file(name).is_file():
        return True
    d = PARQUET_DIR / name
    return d.is_dir() and any(d.rglob("*.parquet"))


def save_parquet(df, name: str) -> Path:
    """派生表落盘到 data/derived/<name>.parquet。"""
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    out = DERIVED_DIR / f"{name}.parquet"
    df.to_parquet(out, index=False, compression="zstd")
    return out
