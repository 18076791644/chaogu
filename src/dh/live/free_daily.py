# -*- coding: utf-8 -*-
"""免费日增量数据源（收盘后）：腾讯批量行情 + 东财涨停/炸板/跌停池 + 东财龙虎榜。

字段口径对齐 E 盘 Tushare 表：
  daily        <- 腾讯 qt.gtimg.cn 批量行情快照（收盘后 = 当日日线；vol 手 / amount 千元）
  limit_list_d <- 东财 push2ex 涨停池(U) / 炸板池(Z) / 跌停池(D)
  top_list     <- 东财 datacenter RPT_DAILYBILLBOARD_DETAILSNEW
  top_inst     <- 东财 datacenter RPT_BILLBOARD_DAILYDETAILSBUY / ...SELL
"""
from __future__ import annotations

import os
import time

import pandas as pd
import requests

from dh.data.duck import connect, src
from dh.live import quotes as tq

EM_UT = os.environ.get("DH_EM_UT", "")
_s = requests.Session()
_s.headers.update({"User-Agent": tq.UA, "Referer": "https://quote.eastmoney.com/"})


def _get_json(url: str, timeout: float = 20.0, tries: int = 4) -> dict:
    last: Exception | None = None
    for i in range(tries):
        try:
            r = _s.get(url, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (i + 1))
    assert last is not None
    raise last


def _iso(date: str) -> str:
    return f"{date[:4]}-{date[4:6]}-{date[6:8]}"


def em_ts_code(code: str) -> str:
    """东财 6 位代码 -> ts_code（按代码前缀判断交易所）。"""
    code = str(code).zfill(6)
    if code.startswith("920") or code.startswith(("4", "8")):
        return f"{code}.BJ"
    if code.startswith(("6", "9")):
        return f"{code}.SH"
    return f"{code}.SZ"


def _hms(v) -> str | None:
    """东财 HHMMSS 整数（92500）-> Tushare 同款字符串 '92500'。"""
    if v is None:
        return None
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return None
    if iv <= 0:
        return None
    return str(iv)


def _up_stat(zttj) -> str | None:
    """zttj {days, ct} -> Tushare up_stat 'ct/days'（如 4/5 = 5天4板）。"""
    if not zttj:
        return None
    days = zttj.get("days")
    ct = zttj.get("ct")
    if days is None or ct is None:
        return None
    return f"{ct}/{days}"


def load_all_ts_codes() -> list[str]:
    con = connect()
    rows = con.execute(f"select distinct ts_code from {src('stock_basic')} order by 1").fetchall()
    return [r[0] for r in rows]


def fetch_daily(date: str, ts_codes: list[str] | None = None, batch: int = 100,
                workers: int = 24) -> pd.DataFrame:
    """腾讯批量行情快照 -> Tushare daily 口径（收盘后运行）。"""
    codes = ts_codes or load_all_ts_codes()
    res = tq.fetch_quotes(codes, source="tencent", batch=batch, workers=workers)
    if res.get("failed"):
        raise RuntimeError(f"行情批次失败 {res['failed']}，拒绝写入不完整日线")
    df = pd.DataFrame(res["rows"])
    if df.empty:
        return df
    # 只保留行情日期 == date 的（排除停牌/旧快照）
    df = df[df["quote_time"].astype(str).str[:8] == date].copy()

    vol = df["volume"].astype("float64")
    star = df["ts_code"].str.startswith(("688", "689"))
    vol = vol.where(~star, vol / 100.0)  # 科创板腾讯返回“股”，换算成“手”

    amount = df["amount_wan"].astype("float64") * 10.0  # 万元 -> 千元（兜底）
    if "amount_yuan" in df.columns:
        ay = df["amount_yuan"].astype("float64") / 1000.0  # 元 -> 千元（更精确）
        amount = ay.where(ay.notna(), amount)

    out = pd.DataFrame({
        "ts_code": df["ts_code"],
        "trade_date": date,
        "open": df["open"],
        "high": df["high"],
        "low": df["low"],
        "close": df["price"],
        "pre_close": df["prev_close"],
        "change": df["change"],
        "pct_chg": df["pct"],
        "vol": vol,
        "amount": amount,
    })
    out = out[out["vol"] > 0].reset_index(drop=True)  # 剔除退市/无成交（0 量）
    return out


def _pool_rows(pool: list[dict] | None, date: str, limit: str) -> list[dict]:
    out = []
    for r in pool or []:
        if limit in ("U", "Z"):
            open_times = r.get("zbc")
            first_time = _hms(r.get("fbt"))
            last_time = _hms(r.get("lbt"))
            limit_times = r.get("lbc")
            up = _up_stat(r.get("zttj"))
        else:  # D
            open_times = r.get("oc")
            first_time = None
            last_time = _hms(r.get("lbt"))
            limit_times = r.get("days")
            up = None
        p = r.get("p")
        out.append({
            "trade_date": date,
            "ts_code": em_ts_code(r.get("c", "")),
            "industry": r.get("hybk"),
            "name": r.get("n"),
            "close": (p / 1000.0) if p is not None else None,
            "pct_chg": r.get("zdp"),
            "amount": r.get("amount"),
            "limit_amount": None,
            "float_mv": r.get("ltsz"),
            "total_mv": r.get("tshare"),
            "turnover_ratio": r.get("hs"),
            "fd_amount": r.get("fund"),
            "first_time": first_time,
            "last_time": last_time,
            "open_times": open_times,
            "up_stat": up,
            "limit_times": limit_times,
            "limit": limit,
            "swing": None,
        })
    return out


def fetch_limit_pools(date: str) -> pd.DataFrame:
    """东财涨停池 / 炸板池 / 跌停池 -> Tushare limit_list_d 口径。"""
    if not EM_UT:
        raise RuntimeError('请先配置 DH_EM_UT 环境变量')
    base = (
        "https://push2ex.eastmoney.com/getTopic{u}Pool?ut={ut}&dpt=wz.ztzt"
        "&Pageindex=0&pagesize=500&sort={sort}&date={date}"
    )
    rows: list[dict] = []
    # 注意：跌停池用 fbt:asc 会返回空，必须 sort=fund:asc
    for u, sort, limit in (("ZT", "fbt:asc", "U"), ("ZB", "fbt:asc", "Z"), ("DT", "fund:asc", "D")):
        d = _get_json(base.format(u=u, ut=EM_UT, sort=sort, date=date))
        payload = d.get("data") or {}
        pool = payload.get("pool") or []
        if "pool" not in payload or int(payload.get("tc") or 0) > len(pool):
            raise RuntimeError(f"{u} 池未完整返回，拒绝截断数据")
        rows += _pool_rows(pool, date, limit)
        time.sleep(0.3)
    cols = [
        "trade_date", "ts_code", "industry", "name", "close", "pct_chg", "amount",
        "limit_amount", "float_mv", "total_mv", "turnover_ratio", "fd_amount",
        "first_time", "last_time", "open_times", "up_stat", "limit_times", "limit", "swing",
    ]
    return pd.DataFrame(rows, columns=cols)


def fetch_top_list(date: str) -> pd.DataFrame:
    """东财龙虎榜每日明细 -> Tushare top_list 口径。"""
    url = (
        "https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_DAILYBILLBOARD_DETAILSNEW"
        f"&columns=ALL&filter=(TRADE_DATE%3D%27{_iso(date)}%27)&pageNumber=1&pageSize=500"
        "&source=WEB&client=WEB"
    )
    d = _get_json(url)
    if int((d.get("result") or {}).get("pages") or 1) > 1:
        raise RuntimeError("龙虎榜结果超过单页，拒绝写入不完整数据")
    data = (d.get("result") or {}).get("data") or []
    cols = [
        "trade_date", "ts_code", "name", "close", "pct_change", "turnover_rate", "amount",
        "l_sell", "l_buy", "l_amount", "net_amount", "net_rate", "amount_rate",
        "float_values", "reason",
    ]
    out = []
    for r in data:
        out.append({
            "trade_date": date,
            "ts_code": r.get("SECUCODE"),
            "name": r.get("SECURITY_NAME_ABBR"),
            "close": r.get("CLOSE_PRICE"),
            "pct_change": r.get("CHANGE_RATE"),
            "turnover_rate": r.get("TURNOVERRATE"),
            "amount": r.get("ACCUM_AMOUNT"),
            "l_sell": r.get("BILLBOARD_SELL_AMT"),
            "l_buy": r.get("BILLBOARD_BUY_AMT"),
            "l_amount": r.get("BILLBOARD_DEAL_AMT"),
            "net_amount": r.get("BILLBOARD_NET_AMT"),
            "net_rate": r.get("DEAL_NET_RATIO"),
            "amount_rate": r.get("DEAL_AMOUNT_RATIO"),
            "float_values": r.get("FREE_MARKET_CAP"),
            "reason": r.get("EXPLANATION"),
        })
    return pd.DataFrame(out, columns=cols)


def fetch_top_inst(date: str) -> pd.DataFrame:
    """东财龙虎榜营业部明细（买入榜 + 卖出榜）-> Tushare top_inst 口径。"""
    cols = [
        "trade_date", "ts_code", "exalter", "buy", "buy_rate", "sell", "sell_rate",
        "net_buy", "side", "reason",
    ]
    out = []
    for report, side in (
        ("RPT_BILLBOARD_DAILYDETAILSBUY", "0"),
        ("RPT_BILLBOARD_DAILYDETAILSSELL", "1"),
    ):
        page = 1
        while True:
            url = (
                f"https://datacenter-web.eastmoney.com/api/data/v1/get?reportName={report}"
                f"&columns=ALL&filter=(TRADE_DATE%3D%27{_iso(date)}%27)&pageNumber={page}"
                "&pageSize=500&source=WEB&client=WEB"
            )
            d = _get_json(url)
            res = d.get("result") or {}
            data = res.get("data") or []
            if not data:
                raise RuntimeError(f"营业部明细 {report} 第 {page} 页为空")
            for r in data:
                amt = r.get("ACCUM_AMOUNT") or 0
                buy = r.get("BUY")
                sell = r.get("SELL")
                out.append({
                    "trade_date": date,
                    "ts_code": r.get("SECUCODE"),
                    "exalter": r.get("OPERATEDEPT_NAME"),
                    "buy": buy,
                    "buy_rate": round(buy / amt * 100, 2) if amt and buy is not None else None,
                    "sell": sell,
                    "sell_rate": round(sell / amt * 100, 2) if amt and sell is not None else None,
                    "net_buy": r.get("NET"),
                    "side": side,
                    "reason": r.get("EXPLANATION"),
                })
            pages = res.get("pages") or 1
            if page >= pages:
                break
            page += 1
            time.sleep(0.3)
    return pd.DataFrame(out, columns=cols)


FETCHERS = {
    "daily": fetch_daily,
    "limit_list_d": fetch_limit_pools,
    "top_list": fetch_top_list,
    "top_inst": fetch_top_inst,
}

