# -*- coding: utf-8 -*-
"""免费行情源适配器：腾讯 qt.gtimg.cn（主）、新浪 hq.sinajs.cn（备）。

只做两件事：
  1. 批量抓取原始文本（原样保留，便于事后复核与重解析）
  2. 把原始文本解析成统一字段的 dict 列表

集合竞价（09:15-09:25）期间，“当前价”通常就是竞价匹配价、“成交量”是已匹配量；
不同源字段语义可能有细微差异，因此录盘器会同时保存原始文本。
"""
from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import requests

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120 Safari/537.36"
)
TENCENT_URL = "https://qt.gtimg.cn/q="
SINA_URL = "https://hq.sinajs.cn/list="
SINA_REFERER = "https://finance.sina.com.cn/"

_tls = threading.local()


def _session() -> requests.Session:
    s = getattr(_tls, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": UA})
        _tls.session = s
    return s


def ts_to_prefixed(ts_code: str) -> str:
    code, _, ex = ts_code.partition(".")
    prefix = {"SH": "sh", "SZ": "sz", "BJ": "bj"}.get(ex.upper())
    if not prefix:
        raise ValueError(f"unknown exchange: {ts_code}")
    return prefix + code


def prefixed_to_ts(prefixed: str) -> str:
    m = re.fullmatch(r"(sh|sz|bj)(\d{6})", prefixed.strip().lower())
    if not m:
        raise ValueError(f"bad prefixed code: {prefixed}")
    return f"{m.group(2)}.{m.group(1).upper()}"


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _i(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


# 腾讯 qt.gtimg.cn 字段下标（按 "~" 分隔）
_TENCENT = {
    "name": 1, "code": 2, "price": 3, "prev_close": 4, "open": 5, "volume": 6,
    "outer_vol": 7, "inner_vol": 8,
    "bid1": 9, "bid1_vol": 10, "bid2": 11, "bid2_vol": 12, "bid3": 13, "bid3_vol": 14,
    "bid4": 15, "bid4_vol": 16, "bid5": 17, "bid5_vol": 18,
    "ask1": 19, "ask1_vol": 20, "ask2": 21, "ask2_vol": 22, "ask3": 23, "ask3_vol": 24,
    "ask4": 25, "ask4_vol": 26, "ask5": 27, "ask5_vol": 28,
    "quote_time": 30, "change": 31, "pct": 32, "high": 33, "low": 34,
    "amount_wan": 37, "turnover": 38, "pe_ttm": 39, "amplitude": 43,
    "float_mv": 44, "total_mv": 45, "pb": 46, "limit_up": 47, "limit_down": 48,
    "volume_ratio": 49, "avg_price": 51,
}
_TENCENT_STR = {"name", "code", "quote_time"}
_TENCENT_INT = {"volume"}


def parse_tencent(text: str) -> list[dict]:
    """解析 qt.gtimg.cn 返回文本。"""
    rows: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("v_"):
            continue
        key, sep, rest = line.partition("=")
        if not sep:
            continue
        body = rest.strip().strip('";')
        parts = body.split("~")
        if len(parts) < 52:
            continue
        try:
            ts_code = prefixed_to_ts(key[2:])
        except ValueError:
            continue
        row: dict = {"ts_code": ts_code, "source": "tencent"}
        for name, idx in _TENCENT.items():
            v = parts[idx] if idx < len(parts) else ""
            if name in _TENCENT_STR:
                row[name] = v
            elif name in _TENCENT_INT:
                row[name] = _i(v)
            else:
                row[name] = _f(v)
        # 字段 35 形如 "10.90/401138/438503617"（价格/成交量/成交额元），成交额精确到元
        seg = parts[35].split("/") if len(parts) > 35 else []
        row["amount_yuan"] = _f(seg[2]) if len(seg) >= 3 else None
        rows.append(row)
    return rows


def parse_sina(text: str) -> list[dict]:
    """解析 hq.sinajs.cn 返回文本。"""
    rows: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("var hq_str_"):
            continue
        m = re.match(r'var hq_str_([A-Za-z0-9]+)="(.*)";?\s*$', line)
        if not m:
            continue
        try:
            ts_code = prefixed_to_ts(m.group(1))
        except ValueError:
            continue
        p = m.group(2).split(",")
        if len(p) < 32:
            continue
        amt = _f(p[9])
        row = {
            "ts_code": ts_code, "source": "sina",
            "name": p[0], "open": _f(p[1]), "prev_close": _f(p[2]), "price": _f(p[3]),
            "high": _f(p[4]), "low": _f(p[5]),
            "volume": _i(p[8]),  # 股
            "amount_wan": (amt / 10000.0) if amt is not None else None,
            "bid1_vol": _i(p[10]), "bid1": _f(p[11]),
            "bid2_vol": _i(p[12]), "bid2": _f(p[13]),
            "bid3_vol": _i(p[14]), "bid3": _f(p[15]),
            "bid4_vol": _i(p[16]), "bid4": _f(p[17]),
            "bid5_vol": _i(p[18]), "bid5": _f(p[19]),
            "ask1_vol": _i(p[20]), "ask1": _f(p[21]),
            "ask2_vol": _i(p[22]), "ask2": _f(p[23]),
            "ask3_vol": _i(p[24]), "ask3": _f(p[25]),
            "ask4_vol": _i(p[26]), "ask4": _f(p[27]),
            "ask5_vol": _i(p[28]), "ask5": _f(p[29]),
            "quote_time": f"{p[30]} {p[31]}",
        }
        rows.append(row)
    return rows


def _http_get(url: str, referer: str | None = None, timeout: float = 8.0, retries: int = 2) -> bytes:
    last: Exception | None = None
    for _ in range(retries + 1):
        try:
            r = _session().get(url, headers={"Referer": referer} if referer else None, timeout=timeout)
            r.raise_for_status()
            return r.content
        except Exception as exc:  # noqa: BLE001
            last = exc
    assert last is not None
    raise last


def fetch_batch_tencent(prefixed: list[str], timeout: float = 8.0) -> str:
    return _http_get(TENCENT_URL + ",".join(prefixed), timeout=timeout).decode("gbk", errors="replace")


def fetch_batch_sina(prefixed: list[str], timeout: float = 8.0) -> str:
    return _http_get(
        SINA_URL + ",".join(prefixed), referer=SINA_REFERER, timeout=timeout
    ).decode("gbk", errors="replace")


def fetch_quotes(
    ts_codes: Iterable[str],
    source: str = "tencent",
    batch: int = 60,
    workers: int = 8,
    timeout: float = 8.0,
    executor: ThreadPoolExecutor | None = None,
) -> dict:
    """并发批量抓取并解析。

    传入常驻 executor 可复用线程内的 requests.Session（keep-alive），
    预热后一轮 3186 只约 1~1.6 秒。

    返回 {"raw": 原始文本, "rows": 解析后的 dict 列表, "failed": 失败批次数,
          "batches": 批次数, "elapsed": 秒}
    """
    codes = list(ts_codes)
    pref = [ts_to_prefixed(c) for c in codes]
    chunks = [pref[i:i + batch] for i in range(0, len(pref), batch)]
    fetcher = fetch_batch_tencent if source == "tencent" else fetch_batch_sina
    t0 = time.time()

    def work(i: int):
        try:
            return i, fetcher(chunks[i], timeout=timeout), None
        except Exception as exc:  # noqa: BLE001
            return i, "", repr(exc)

    raws: list[str] = [""] * len(chunks)
    failed = 0
    if executor is not None:
        results = list(executor.map(work, range(len(chunks))))
    else:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            results = list(ex.map(work, range(len(chunks))))
    for i, txt, err in results:
        raws[i] = txt
        if err:
            failed += 1

    raw_text = "\n".join(raws)
    parser = parse_tencent if source == "tencent" else parse_sina
    rows = parser(raw_text)
    return {
        "raw": raw_text,
        "rows": rows,
        "failed": failed,
        "batches": len(chunks),
        "elapsed": round(time.time() - t0, 3),
    }
