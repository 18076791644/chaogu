"""Independent after-close collector. No trading writes or membership credentials."""

import concurrent.futures as cf
from datetime import datetime
import json
from pathlib import Path
import threading
import time
import zlib

import pandas as pd
import requests

BASE = Path("data/cloud")
ROOT = BASE / "free_archive"
CLOCK = [f"{m//60:02}{m%60:02}" for m in [*range(570, 691), *range(781, 901)]]
local = threading.local()


def decode(day, code, bars, ticker, close):
    if ticker["date"] != day:
        raise ValueError("date")
    quotes = {r[0][8:]: r for r in bars if r[0][:8] == day}
    flow = {r[0]: r for r in (line.split() for line in ticker["data"])}
    out = []
    last = 0
    for t in CLOCK:
        if t not in flow:
            last = None
            continue
        amount = round(float(flow[t][3]) * 100)
        if t not in quotes or last is None or amount < last:
            last = amount
            continue
        _, o, c, h, l, v, *_ = quotes[t]
        o, c, h, l, v = map(float, (o, c, h, l, v))
        if not (0 < l <= min(o, c) <= max(o, c) <= h and v >= 0 and amount >= last):
            raise ValueError("invalid")
        out.append(
            (
                code,
                f"{day[:4]}-{day[4:6]}-{day[6:]} {t[:2]}:{t[2:]}:00",
                o,
                c,
                h,
                l,
                v * 100,
                (amount - last) / 100,
            )
        )
        last = amount
    if (
        not out
        or not out[-1][1].endswith("15:00:00")
        or abs(c - close) > 0.005
        or abs(float(flow["1500"][1]) - close) > 0.005
    ):
        raise ValueError("close")
    return out


def download(job):
    day, cache, code, close = job
    dest = cache / code
    previous = 0
    if dest.exists():
        previous = len(json.loads(zlib.decompress(dest.read_bytes())))
        if previous == len(CLOCK):
            return "cached"
    if not hasattr(local, "session"):
        local.session = requests.Session()
        local.session.headers.update(
            {"Referer": "https://gu.qq.com/", "User-Agent": "Mozilla/5.0"}
        )
    key = code[-2:].lower() + code[:6]

    def get(endpoint):
        time.sleep(0.28)
        res = local.session.get(
            "https://ifzq.gtimg.cn/appstock/app/" + endpoint, timeout=8
        )
        res.raise_for_status()
        return res.json()["data"][key]

    try:
        bars = get("kline/mkline?param=" + key + ",m1,,320")["m1"]
        ticker = get("minute/query?code=" + key)["data"]
        rows = decode(day, code, bars, ticker, close)
        if len(rows) <= previous:
            return "cached"
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(zlib.compress(json.dumps(rows).encode(), 2))
        tmp.replace(dest)
        return "ok"
    except Exception as exc:
        if previous:
            return "cached"
        return type(exc).__name__ + (
            ":" + str(exc)[:16] if isinstance(exc, (KeyError, ValueError)) else ""
        )


def collect(day):
    src = BASE / "free" / f"{day}.parquet"
    if not src.exists():
        from free_mode import codes, close_frame
        from dh.live import quotes as live

        names = codes()
        result = live.fetch_quotes(names, batch=100, workers=5)
        if result["failed"]:
            raise ValueError("incomplete daily")
        frame = close_frame(result["rows"], day, len(names))
    else:
        frame = pd.read_parquet(src)
    if (
        len(frame) < 2500
        or not frame.ts_code.is_unique
        or not frame.trade_date.astype(str).eq(day).all()
    ):
        raise ValueError("daily snapshot")
    cache = ROOT / "cache" / day
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [
        (day, cache, r.ts_code, r.close)
        for r in frame.itertuples()
        if r.volume > 0 and str(r.quote_time).startswith(day)
    ]
    if len(jobs) < 2500:
        raise ValueError("coverage")
    for attempt in range(3):
        failed = {}
        with cf.ThreadPoolExecutor(5) as pool:
            for i, (job, status) in enumerate(zip(jobs, pool.map(download, jobs))):
                if status not in ("cached", "ok"):
                    failed[job[2]] = status
                if i % 200 == 0 or i == 20:
                    print(
                        day,
                        attempt,
                        i,
                        len(failed),
                        list(failed.items())[:2],
                        flush=True,
                    )
        if not failed:
            break
        time.sleep(10)
    from archive_pack import publish

    publish(day, frame, cache, jobs, failed)


if __name__ == "__main__":
    collect(datetime.now().strftime("%Y%m%d"))
