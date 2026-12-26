# -*- coding: utf-8 -*-
"""L3 候选池 v0：首板捉妖池 / 二板定龙头池。

只用 E 盘现有数据（limit_events + daily + cyq_perf）。
1 分钟维度（涨停速度 / 承接）等 stk_mins 3 年数据拉齐后再加。

分层（漏斗）：
  pool_0  首板/二板 + 主板 + 非 ST
  pool_1  + 封板质量：10:30 前封板 & 开板 <= 1 次 & 封单额/成交额 >= 10%
  pool_2  + 妖股基因：流通市值 <= 100 亿 & 股价 <= 30 & 换手 2~35% & 量比(5日) >= 1.3
  pool_3  + 筹码：winner_rate >= 60%（获利盘比例）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dh.data.duck import DERIVED_DIR, connect, src

FIRST_BOARD_RULES = {
    "max_first_time_min": 60,
    "max_open_times": 1,
    "min_fd_ratio": 0.10,
    "max_float_mv": 1e10,
    "max_close": 30.0,
    "min_turnover": 2.0,
    "max_turnover": 35.0,
    "min_vol_ratio_5d": 1.3,
    "min_winner_rate": 60.0,
}
SECOND_BOARD_RULES = dict(FIRST_BOARD_RULES)

POOL_LEVELS = ("pool_0", "pool_1", "pool_2", "pool_3")


def load_pool_features(limit_events_path: str | None = None) -> pd.DataFrame:
    """limit_events + daily(均量/20日前收/前日成交额) + stk_auction_o + cyq_perf + 60日涨停次数。"""
    con = connect()
    ev_path = limit_events_path or f"{DERIVED_DIR}/limit_events.parquet"
    sql = f"""
    with e as (select * from read_parquet('{ev_path}')),
    d as (
        select ts_code, trade_date, vol, amount,
               avg(vol) over (partition by ts_code order by trade_date
                              rows between 5 preceding and 1 preceding) as vol5,
               lag(close, 20) over (partition by ts_code order by trade_date) as close_20,
               lag(amount) over (partition by ts_code order by trade_date) as prev_amount
        from {src('daily')}
        where trade_date >= '20191101'
    ),
    a as (
        select ts_code, trade_date, amount as auc_amount
        from {src('stk_auction_o')}
    ),
    c as (
        select ts_code, trade_date, winner_rate, cost_15pct, cost_50pct, cost_85pct
        from {src('cyq_perf')}
    )
    select e.*, d.vol, d.vol5, d.close_20, d.prev_amount, a.auc_amount,
           c.winner_rate, c.cost_15pct, c.cost_50pct, c.cost_85pct
    from e
    left join d on d.ts_code = e.ts_code and d.trade_date = e.trade_date
    left join a on a.ts_code = e.ts_code and a.trade_date = e.trade_date
    left join c on c.ts_code = e.ts_code and c.trade_date = e.trade_date
    """
    df = con.execute(sql).fetch_df()

    # 过去 60 个交易日（不含当日）的涨停次数 —— 股性 / 是否首次涨停
    cnt_sql = f"""
    with cal as (
        select cal_date, row_number() over (order by cal_date) as rk
        from {src('trade_cal')}
        where exchange = 'SSE' and is_open = 1
    ),
    uu as (
        select ts_code, trade_date from {src('limit_list_d')} where "limit" = 'U'
    )
    select uu.ts_code, uu.trade_date,
           count(*) over (partition by uu.ts_code order by cal.rk
                          range between 60 preceding and 1 preceding) as cnt_u_60d
    from uu join cal on cal.cal_date = uu.trade_date
    """
    cu = con.execute(cnt_sql).fetch_df()
    df = df.merge(cu, on=["ts_code", "trade_date"], how="left")
    df["cnt_u_60d"] = df["cnt_u_60d"].fillna(0).astype("int64")

    df["fd_ratio"] = df["fd_amount"] / df["amount"].replace(0, np.nan)
    df["vol_ratio_5d"] = df["vol"] / df["vol5"].replace(0, np.nan)
    df["auc_ratio"] = df["auc_amount"] / (df["prev_amount"] * 1000.0)  # 竞价额(元) / 昨日成交额(千元*1000)
    df["ret20"] = df["close"] / df["close_20"] - 1
    df["above_c85"] = df["close"] >= df["cost_85pct"]
    df["chip_conc"] = (df["cost_85pct"] - df["cost_15pct"]) / df["cost_50pct"].replace(0, np.nan)
    df["is_st"] = df["name"].fillna("").str.contains("ST", case=False)
    return df


def _base_mask(df: pd.DataFrame, rules: dict) -> pd.Series:
    """封板质量层（不含 主板/非ST，两者在 pool_0 里判）。"""
    return (
        (df["first_time_min"] <= rules["max_first_time_min"])
        & (df["open_times"] <= rules["max_open_times"])
        & (df["fd_ratio"] >= rules["min_fd_ratio"])
    )


def _gene_mask(df: pd.DataFrame, rules: dict) -> pd.Series:
    """妖股基因层。"""
    return (
        (df["float_mv"] <= rules["max_float_mv"])
        & (df["close"] <= rules["max_close"])
        & (df["turnover_ratio"].between(rules["min_turnover"], rules["max_turnover"]))
        & (df["vol_ratio_5d"] >= rules["min_vol_ratio_5d"])
    )


def add_pool_flags(
    df: pd.DataFrame,
    first_rules: dict = FIRST_BOARD_RULES,
    second_rules: dict = SECOND_BOARD_RULES,
) -> pd.DataFrame:
    """给事件表加上 首板池(fb_pool_0..3) / 二板池(sb_pool_0..3) 标记。"""
    df = df.copy()
    main_nonst = (df["market"] == "主板") & (~df["is_st"])
    is_u = df["limit_type"] == "U"

    for prefix, is_leg, rules in (
        ("fb", is_u & (df["limit_times"] == 1), first_rules),
        ("sb", is_u & (df["limit_times"] == 2), second_rules),
    ):
        base = _base_mask(df, rules)
        gene = _gene_mask(df, rules)
        chip = df["winner_rate"] >= rules["min_winner_rate"]
        df[f"{prefix}_pool_0"] = is_leg & main_nonst
        df[f"{prefix}_pool_1"] = df[f"{prefix}_pool_0"] & base
        df[f"{prefix}_pool_2"] = df[f"{prefix}_pool_1"] & gene
        df[f"{prefix}_pool_3"] = df[f"{prefix}_pool_2"] & chip
    return df


def first_board_score(df: pd.DataFrame) -> pd.Series:
    """首板捉妖 v0.1 评分（五维 + 妖股基因，加分制；不满足硬条件也参与排序）。

    评分项（满分 ~10.5）：
      早封板 (<=60 分钟, 0~2) · 开板次数 (0 次 2 / 1 次 1) · 封单比 (0~2)
      流通市值 (<=50 亿 1 / <=100 亿 0.5) · 股价 (<=15 元 1 / <=30 元 0.5)
      换手 (5~20% 1 / 2~35% 0.5) · 获利盘 (>=80% 1 / >=60% 0.5)
      量比 (1~5, 0.5)
    """
    s = pd.Series(0.0, index=df.index)
    s += np.clip((60 - df["first_time_min"]) / 60, 0, 1) * 2
    s += np.where(df["open_times"] == 0, 2, np.where(df["open_times"] <= 1, 1, 0))
    s += np.clip(df["fd_ratio"], 0, 1) * 2
    s += np.where(df["float_mv"] <= 5e9, 1, np.where(df["float_mv"] <= 1e10, 0.5, 0))
    s += np.where(df["close"] <= 15, 1, np.where(df["close"] <= 30, 0.5, 0))
    s += np.where(
        df["turnover_ratio"].between(5, 20), 1,
        np.where(df["turnover_ratio"].between(2, 35), 0.5, 0),
    )
    s += np.where(df["winner_rate"] >= 80, 1, np.where(df["winner_rate"] >= 60, 0.5, 0))
    s += np.where(df["vol_ratio_5d"].between(1, 5), 0.5, 0)
    return s.round(3)


def first_board_score_v2(df: pd.DataFrame) -> pd.Series:
    """首板捉妖 v0.2 评分 = v0.1 + 竞价额占比 + 站上 85% 成本线 + 60 日内首次涨停。"""
    s = first_board_score(df).astype(float)
    ar = df["auc_ratio"].fillna(0.0)
    s += np.where(
        ar >= 0.10, 2.0,
        np.where(ar >= 0.05, 1.5, np.where(ar >= 0.02, 1.0, np.where(ar >= 0.01, 0.5, 0.0))),
    )
    s += np.where(df["above_c85"].fillna(False), 0.5, 0.0)
    s += np.where(df["cnt_u_60d"].fillna(0) == 0, 0.5, 0.0)
    return s.round(3)


def add_first_board_rank(df: pd.DataFrame) -> pd.DataFrame:
    """给首板行加 fb_score/fb_rank (v0.1) 与 fb_score_v2/fb_rank_v2 (v0.2)。"""
    df = df.copy()
    cols = ("fb_score", "fb_rank", "fb_score_v2", "fb_rank_v2")
    for c in cols:
        df[c] = np.nan
    fb_mask = (df["limit_type"] == "U") & (df["limit_times"] == 1) & (df["market"] == "主板")
    fb_mask &= ~df["is_st"]
    fb = df.loc[fb_mask].sort_values(["trade_date", "ts_code"]).copy()
    fb["fb_score"] = first_board_score(fb)
    fb["fb_rank"] = fb.groupby("trade_date")["fb_score"].rank(ascending=False, method="first")
    fb["fb_score_v2"] = first_board_score_v2(fb)
    fb["fb_rank_v2"] = fb.groupby("trade_date")["fb_score_v2"].rank(ascending=False, method="first")
    for c in cols:
        df.loc[fb_mask, c] = fb[c]
    return df
