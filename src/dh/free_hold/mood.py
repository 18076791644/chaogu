"""Original temperature rules applied to permitted fields."""

import pandas as pd
import numpy as np
from .source import raw, db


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


def mood(out, em):
    with db() as c:
        for k in ("daily", "stk_limit", "stock_st"):
            raw(c, k)
        if em:
            raw(c, "limit_list_d")
            c.execute(
                """create temp table pool as select ts_code,trade_date dt,"limit" kind,limit_times height from limit_list_d where trade_date between '20240101' and '20261225' """
            )
        else:
            c.execute(
                """create temp table pool as with a as (select ts_code,trade_date dt,d.close=l.up_limit sealed,d.high=l.up_limit touch,d.close=l.down_limit down,
    sum((d.close<>l.up_limit)::int) over(partition by ts_code order by trade_date) grp from daily d join stk_limit l using(ts_code,trade_date)
    anti join stock_st using(ts_code,trade_date) where trade_date between '20240101' and '20261225'),
    b as (select *,sum(sealed::int) over(partition by ts_code,grp order by dt) height from a)
    select ts_code,dt,case when sealed then 'U' when down then 'D' else 'Z' end kind,height from b where sealed or touch or down"""
            )
        c.read_parquet(str(out / "cal.parquet")).create_view("calendar")
        df = c.execute(
            """with p as (select dt,count(*) filter(kind='U') lu,count(*) filter(kind='D') ld,count(*) filter(kind='Z') zha,
  max(height) filter(kind='U') max_lb,count(*) filter(kind='U' and height=1) lb1,count(*) filter(kind='U' and height=2) lb2,
  count(*) filter(kind='U' and height=1 and (ts_code like '00%.SZ' or ts_code like '60%.SH')) m1,
  count(*) filter(kind='U' and height=2 and (ts_code like '00%.SZ' or ts_code like '60%.SH')) m2 from pool group by dt),
  a as (select c.dt,avg(100*(d.close/d.pre_close-1)) filter(u.kind='U') prem_close,
  avg(100*(d.close/d.pre_close-1)) day_breadth,
  count(*) filter(u.kind='U' and d.close/d.pre_close<=.93) nuke,
  count(*) filter(d.close>d.pre_close)/nullif(count(*) filter(d.close<>d.pre_close),0) breadth
  from calendar c join daily d on d.trade_date=c.dt left join pool u on u.dt=c.prev and u.ts_code=d.ts_code group by c.dt)
  select * from a join p using(dt) order by dt"""
        ).df()
    df["seal_rate"] = df.lu / (df.lu + df.zha)
    df["jj_rate"] = df.lb2 / df.lb1.shift().replace(0, np.nan)
    df["jj_rate_main"] = df.m2 / df.m1.shift().replace(0, np.nan)
    df["temp"] = compute_temperature(df).round(1)
    df["temp_chg"] = df.temp.diff()
    df["last"] = df.temp.shift()
    df["risk"] = [
        classify_state(
            r.temp,
            r.last,
            r.seal_rate,
            r.max_lb,
            r.prem_close,
            None,
            r.nuke,
            r.lu,
            None,
        )
        == "退潮"
        or (r.prem_close < 0 and r.breadth < 0.4)
        for r in df.itertuples()
    ]
    return df
