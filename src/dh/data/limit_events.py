# -*- coding: utf-8 -*-
"""涨停事件表（limit_events）：limit_list_d + daily + stk_limit + stock_basic + trade_cal。

输出列（data/derived/limit_events.parquet）：
  trade_date, ts_code, name, industry, market, limit_type(U/Z/D), limit_times, open_times,
  first_time, last_time, first_time_hms, first_time_min, fd_amount, amount, turnover_ratio,
  float_mv, total_mv, pct_chg, close, up_stat, open, high, low, pre_close,
  up_limit, down_limit, gap_open_pct, is_yizi,
  next_trade_date, next_open, next_high, next_low, next_close, next_pct_chg,
  next_up_limit, next_down_limit, next_open_pct, next_hit_up, next_close_up
"""
from __future__ import annotations

import pandas as pd

from .duck import connect, save_parquet, src

OPEN_SEC = 9 * 3600 + 30 * 60  # 09:30:00

SQL = f"""
with l as (select * from {src('limit_list_d')}),
d as (
    select ts_code, trade_date, open, high, low, close, pre_close, pct_chg
    from {src('daily')}
),
sl as (select ts_code, trade_date, up_limit, down_limit from {src('stk_limit')}),
b as (select ts_code, any_value(market) as market from {src('stock_basic')} group by 1),
cal as (
    select cal_date, lead(cal_date) over (order by cal_date) as next_date
    from {src('trade_cal')}
    where exchange = 'SSE' and is_open = 1
)
select l.trade_date, l.ts_code, l.name, l.industry, b.market,
       l."limit" as limit_type, l.limit_times, l.open_times, l.first_time, l.last_time,
       l.fd_amount, l.amount, l.turnover_ratio, l.float_mv, l.total_mv, l.pct_chg, l.close, l.up_stat,
       d.open, d.high, d.low, d.pre_close,
       sl.up_limit, sl.down_limit,
       case when d.pre_close is not null and d.pre_close <> 0
            then (d.open / d.pre_close - 1) * 100 end as gap_open_pct,
       case when l."limit" = 'U' and sl.up_limit is not null
                 and d.open >= sl.up_limit - 0.001 and d.low >= sl.up_limit - 0.001
            then true else false end as is_yizi,
       cal.next_date as next_trade_date,
       dn.open as next_open, dn.high as next_high, dn.low as next_low,
       dn.close as next_close, dn.pct_chg as next_pct_chg,
       sln.up_limit as next_up_limit, sln.down_limit as next_down_limit
from l
left join d on d.ts_code = l.ts_code and d.trade_date = l.trade_date
left join sl on sl.ts_code = l.ts_code and sl.trade_date = l.trade_date
left join b on b.ts_code = l.ts_code
left join cal on cal.cal_date = l.trade_date
left join d dn on dn.ts_code = l.ts_code and dn.trade_date = cal.next_date
left join sl sln on sln.ts_code = l.ts_code and sln.trade_date = cal.next_date
"""


def hms_to_sec(v) -> int | None:
    """'92500' / 92500 / '09:25:00' -> 秒数；空值返回 None。"""
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() == "nan":
        return None
    if ":" in s:
        parts = s.split(":")
        h = int(parts[0])
        m = int(parts[1]) if len(parts) > 1 else 0
        sec = int(float(parts[2])) if len(parts) > 2 else 0
        return h * 3600 + m * 60 + sec
    s = s.zfill(6)
    return int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:6])


def hms_text(v) -> str | None:
    sec = hms_to_sec(v)
    if sec is None:
        return None
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def hms_minutes_from_open(v) -> float | None:
    """相对 09:30:00 的分钟数（09:25:00 -> -5.0，09:35:00 -> 5.0）。"""
    sec = hms_to_sec(v)
    if sec is None:
        return None
    return round((sec - OPEN_SEC) / 60.0, 2)


def build_limit_events(save: bool = True) -> pd.DataFrame:
    con = connect()
    df = con.execute(SQL).fetch_df()
    df["first_time_hms"] = df["first_time"].map(hms_text)
    df["last_time_hms"] = df["last_time"].map(hms_text)
    df["first_time_min"] = df["first_time"].map(hms_minutes_from_open)
    df["next_open_pct"] = (df["next_open"] / df["close"] - 1) * 100

    mask = df["next_high"].notna() & df["next_up_limit"].notna()
    hit = pd.Series(pd.NA, index=df.index, dtype="boolean")
    hit.loc[mask] = df.loc[mask, "next_high"] >= df.loc[mask, "next_up_limit"] - 0.001
    df["next_hit_up"] = hit

    mask2 = df["next_close"].notna() & df["next_up_limit"].notna()
    close_up = pd.Series(pd.NA, index=df.index, dtype="boolean")
    close_up.loc[mask2] = df.loc[mask2, "next_close"] >= df.loc[mask2, "next_up_limit"] - 0.001
    df["next_close_up"] = close_up

    if save:
        save_parquet(df, "limit_events")
    return df
