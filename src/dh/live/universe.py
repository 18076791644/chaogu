# -*- coding: utf-8 -*-
"""股票池加载：沪深主板在市股票。"""
from __future__ import annotations

import os

import duckdb
from dh.data.duck import src


def _source(table, directory):
    if directory == DEFAULT_PARQUET_DIR:
        return src(table)
    return f"read_parquet('{directory}/{table}/**/*.parquet')"

DEFAULT_PARQUET_DIR = os.environ.get("DH_PARQUET_DIR", "E:/tigerboard_data/parquet")


def latest_trade_date(parquet_dir: str = DEFAULT_PARQUET_DIR) -> str:
    con = duckdb.connect()
    return con.execute(
        f"select max(trade_date) from {_source('daily', parquet_dir)}"
    ).fetchone()[0]


def load_mainboard_universe(
    asof_date: str | None = None, parquet_dir: str = DEFAULT_PARQUET_DIR
) -> list[str]:
    """沪深主板在市股票 ts_code 列表（如 600000.SH）。

    口径：stock_basic.market = '主板'，且最近一个交易日在 daily 里有记录（排除已退市）。
    """
    con = duckdb.connect()
    if asof_date is None:
        asof_date = latest_trade_date(parquet_dir)
    rows = con.execute(
        f"""
        select distinct d.ts_code
        from {_source('daily', parquet_dir)} d
        join {_source('stock_basic', parquet_dir)} b on b.ts_code = d.ts_code
        where d.trade_date = ? and b.market = '主板'
        order by d.ts_code
        """,
        [asof_date],
    ).fetchall()
    return [r[0] for r in rows]
