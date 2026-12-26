# -*- coding: utf-8 -*-
"""L1 情绪周期引擎：全 A 每日短线情绪指标 + 五态周期 + 仓位闸门（v0）。

口径（v0，阈值待 P1 用真实数据校准）：
  涨停/炸板/跌停家数   <- limit_list_d（"limit" = U / Z / D）
  连板高度 max_lb     <- limit_list_d.limit_times（limit='U'）
  晋级率 jj_rate      <- 今日 2 板数 / 昨日首板数
  昨涨停溢价 prem_*   <- 昨日 limit='U' 的股票今日 pct_chg / 开盘涨幅均值
  核按钮 nuke         <- 昨日涨停今日 pct_chg <= -7 的家数
  涨跌家数 / 成交额   <- daily
  情绪温度 temp       <- 7 个分项的加权分（0~100）
  五态                <- 规则分类：冰点 / 修复 / 主升 / 分歧 / 退潮
  仓位上限            <- 冰点 20% / 修复 40% / 主升 80% / 分歧 50% / 退潮 0%
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dh.data.duck import connect, save_parquet, src

STATE_POSITION_CAP = {"冰点": 0.2, "修复": 0.4, "主升": 0.8, "分歧": 0.5, "退潮": 0.0}
STATE_ALLOWED = {
    "冰点": "急底反转,新周期转势首板",
    "修复": "首板捉妖,二板定龙头,竞价巨量",
    "主升": "全部",
    "分歧": "龙头首板,低吸,N字反包",
    "退潮": "空仓",
}

CAL_SQL = f"""
select cal_date as trade_date
from {src('trade_cal')}
where exchange = 'SSE' and is_open = 1 and cal_date >= '20191128'
  and cal_date <= (select max(trade_date) from {src('limit_list_d')})
order by 1
"""

AGG_SQL = f"""
with l as (
    select l.trade_date, l.ts_code, l."limit" as limit_type, l.limit_times,
           b.market as market
    from {src('limit_list_d')} l
    left join (
        select ts_code, any_value(market) as market from {src('stock_basic')} group by 1
    ) b on b.ts_code = l.ts_code
)
select trade_date,
       count(*) filter (where limit_type = 'U') as lu,
       count(*) filter (where limit_type = 'Z') as zha,
       count(*) filter (where limit_type = 'D') as ld,
       max(case when limit_type = 'U' then limit_times end) as max_lb,
       count(*) filter (where limit_type = 'U' and limit_times = 1) as lb1,
       count(*) filter (where limit_type = 'U' and limit_times = 2) as lb2,
       count(*) filter (where limit_type = 'U' and limit_times >= 3) as lb3p,
       count(*) filter (where limit_type = 'Z' and market = '主板') as zha_main,
       count(*) filter (where limit_type = 'U' and market = '主板') as lu_main,
       max(case when limit_type = 'U' and market = '主板' then limit_times end) as max_lb_main,
       count(*) filter (where limit_type = 'U' and market = '主板' and limit_times = 1) as lb1_main,
       count(*) filter (where limit_type = 'U' and market = '主板' and limit_times = 2) as lb2_main
from l
group by 1
"""

PREM_SQL = f"""
with cal as (
    select cal_date, lag(cal_date) over (order by cal_date) as prev_date
    from {src('trade_cal')}
    where exchange = 'SSE' and is_open = 1
),
lu as (
    select trade_date, ts_code from {src('limit_list_d')} where "limit" = 'U'
),
prev_lu as (
    select c.cal_date as trade_date, lu.ts_code
    from cal c join lu on lu.trade_date = c.prev_date
),
d as (
    select ts_code, trade_date, open, pre_close, pct_chg from {src('daily')}
)
select pl.trade_date,
       count(*) as n_prev_lu,
       avg(d.pct_chg) as prem_close,
       avg(case when d.pre_close > 0 then (d.open / d.pre_close - 1) * 100 end) as prem_open,
       sum(case when d.pct_chg <= -7 then 1 else 0 end) as nuke,
       sum(case when d.pct_chg <= -9.5 then 1 else 0 end) as nuke_hard
from prev_lu pl
join d on d.ts_code = pl.ts_code and d.trade_date = pl.trade_date
group by 1
"""

BREADTH_SQL = f"""
select trade_date,
       count(*) filter (where pct_chg > 0) as up_cnt,
       count(*) filter (where pct_chg < 0) as down_cnt,
       count(*) filter (where pct_chg = 0) as flat_cnt,
       sum(amount) / 1e5 as amount_yi
from {src('daily')}
where trade_date >= '20191128'
group by 1
"""


def _n(x, default: float = 0.0) -> float:
    """转 float；None/NaN 用默认值。"""
    try:
        if x is None:
            return default
        xf = float(x)
        if np.isnan(xf):
            return default
        return xf
    except (TypeError, ValueError):
        return default


def compute_temperature(df: pd.DataFrame) -> pd.Series:
    """情绪温度 0~100（7 分项加权）。"""
    lu_norm = (df["lu"].fillna(0) / 120).clip(0, 1)
    seal = df["seal_rate"].fillna(0).clip(0, 1)
    lb_norm = (df["max_lb"].fillna(0) / 7).clip(0, 1)
    jj_norm = (df["jj_rate"].fillna(0) / 0.5).clip(0, 1)
    prem_norm = ((df["prem_close"].fillna(0) + 3) / 8).clip(0, 1)
    breadth = df["breadth"].fillna(0.5).clip(0, 1)
    ld_pen = (df["ld"].fillna(0) / 40).clip(0, 1)
    return 100 * (
        0.20 * lu_norm
        + 0.18 * seal
        + 0.14 * lb_norm
        + 0.14 * jj_norm
        + 0.18 * prem_norm
        + 0.10 * breadth
        + 0.06 * (1 - ld_pen)
    )


def classify_state(
    temp, temp_prev, seal_rate, max_lb, prem_close, prem_open, nuke, lu, prev_lu
) -> str:
    """五态规则分类（v0，阈值按 2019-11~2026-12 分布定标，待 P1 校准）。"""
    t = _n(temp)
    tp = _n(temp_prev, t)
    seal = _n(seal_rate)
    lb = _n(max_lb)
    prem = _n(prem_close)
    nk = _n(nuke)
    rising = t >= tp

    if t <= 33:
        # 从高潮位直接砸下来（如高潮次日崩盘）算退潮，其余低位算冰点
        if tp >= 60 and t - tp <= -20:
            return "退潮"
        return "冰点"
    if t >= 70 and seal >= 0.65 and prem >= 0:
        return "主升"
    if lb >= 4 and (seal < 0.65 or prem < 0) and t >= 52:
        return "分歧"
    if (prem < -1 and not rising) or (t < 44 and not rising) or nk >= 10:
        return "退潮"
    return "修复"


def build_regime(save: bool = True) -> pd.DataFrame:
    con = connect()
    cal = con.execute(CAL_SQL).fetch_df()
    agg = con.execute(AGG_SQL).fetch_df()
    prem = con.execute(PREM_SQL).fetch_df()
    breadth = con.execute(BREADTH_SQL).fetch_df()

    df = (
        cal.merge(agg, on="trade_date", how="left")
        .merge(prem, on="trade_date", how="left")
        .merge(breadth, on="trade_date", how="left")
        .sort_values("trade_date")
        .reset_index(drop=True)
    )

    total = (df["lu"] + df["zha"]).replace(0, np.nan)
    df["seal_rate"] = df["lu"] / total
    df["zha_rate"] = df["zha"] / total
    total_main = (df["lu_main"] + df["zha_main"]).replace(0, np.nan)
    df["seal_rate_main"] = df["lu_main"] / total_main
    df["breadth"] = df["up_cnt"] / (df["up_cnt"] + df["down_cnt"]).replace(0, np.nan)

    df["prev_lu"] = df["lu"].shift(1)
    df["prev_lb1"] = df["lb1"].shift(1)
    df["prev_lb1_main"] = df["lb1_main"].shift(1)
    df["jj_rate"] = df["lb2"] / df["prev_lb1"].replace(0, np.nan)
    df["jj_rate_main"] = df["lb2_main"] / df["prev_lb1_main"].replace(0, np.nan)

    df["temp"] = compute_temperature(df).round(1)
    df["temp_prev"] = df["temp"].shift(1)
    df["temp_chg"] = df["temp"] - df["temp_prev"]

    df["state"] = [
        classify_state(r.temp, r.temp_prev, r.seal_rate, r.max_lb, r.prem_close,
                       r.prem_open, r.nuke, r.lu, r.prev_lu)
        for r in df.itertuples(index=False)
    ]
    df["position_cap"] = df["state"].map(STATE_POSITION_CAP)
    df["allowed_strategies"] = df["state"].map(STATE_ALLOWED)

    if save:
        save_parquet(df, "regime_daily")
    return df
