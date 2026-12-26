# -*- coding: utf-8 -*-
"""09:15-09:25 集合竞价录盘器（沪深主板全市场）。

轮询节奏：
    09:15:00-09:20:00   每 30 秒
    09:20:00-09:24:00   每 10 秒
    09:24:00-09:25:00   每 3 秒
    09:25:00-09:25:06   每 2 秒（抓最终撮合结果）

用法：
    python src/dh/live/auction_recorder.py --now            # 立刻抓一轮（测试）
    python src/dh/live/auction_recorder.py --wait           # 等到今天 09:14:50 开始
    python src/dh/live/auction_recorder.py --date 20261228 --wait

落盘（data/auction/ 下）：
    raw/<date>/<HHMMSS>.txt.gz          原始响应文本
    snapshots/<date>/<HHMMSS>.parquet   解析后的快照（每轮一个文件）
    logs/<date>.log
    heartbeat.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dh.live import quotes  # noqa: E402
from dh.live.universe import load_mainboard_universe  # noqa: E402

PARQUET_DIR = os.environ.get("DH_PARQUET_DIR", "E:/tigerboard_data/parquet")
DATA_DIR = Path(os.environ.get("DH_DATA_DIR", str(PROJECT_ROOT / "data" / "auction")))
RAW_DIR = DATA_DIR / "raw"
SNAP_DIR = DATA_DIR / "snapshots"
LOG_DIR = DATA_DIR / "logs"
HEARTBEAT = DATA_DIR / "heartbeat.json"

logger = logging.getLogger("auction_recorder")


def setup_logging(date: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)s %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt, datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_DIR / f"{date}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S"))
    logger.addHandler(fh)


def build_schedule(date: str) -> list[datetime]:
    """09:15:00-09:25:06 的轮询时间表（共 58 轮）。"""
    d = datetime.strptime(date, "%Y%m%d")

    def t(h: int, m: int, s: int) -> datetime:
        return d.replace(hour=h, minute=m, second=s, microsecond=0)

    times: list[datetime] = []
    cur = t(9, 15, 0)
    while cur < t(9, 20, 0):
        times.append(cur)
        cur += timedelta(seconds=30)
    cur = t(9, 20, 0)
    while cur < t(9, 24, 0):
        times.append(cur)
        cur += timedelta(seconds=10)
    cur = t(9, 24, 0)
    while cur < t(9, 25, 0):
        times.append(cur)
        cur += timedelta(seconds=3)
    times += [t(9, 25, 0), t(9, 25, 2), t(9, 25, 4), t(9, 25, 6)]
    return times


def is_trading_day(date: str) -> bool:
    try:
        import duckdb

        con = duckdb.connect()
        row = con.execute(
            f"select is_open from read_parquet('{PARQUET_DIR}/trade_cal/**/*.parquet') "
            "where exchange = 'SSE' and cal_date = ?",
            [date],
        ).fetchone()
        if row is not None:
            return bool(row[0])
    except Exception as exc:  # noqa: BLE001
        logger.warning("trade_cal 查询失败，退回周末判断: %s", exc)
    return datetime.strptime(date, "%Y%m%d").weekday() < 5


def write_heartbeat(date: str, status: str, round_idx: int, total: int, rows: int,
                    error: str | None = None) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    hb = {
        "date": date,
        "status": status,
        "round": round_idx,
        "total_rounds": total,
        "rows": rows,
        "error": error,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    HEARTBEAT.write_text(json.dumps(hb, ensure_ascii=False, indent=1), encoding="utf-8")


def run_round(universe: list[str], date: str, label: str, args, executor=None) -> dict:
    """抓一轮：腾讯为主，缺失的用新浪补齐；原始文本 + 解析结果都落盘。"""
    import pandas as pd

    t0 = time.time()
    res = quotes.fetch_quotes(
        universe, source="tencent", batch=args.batch, workers=args.workers, executor=executor
    )
    rows = res["rows"]
    raw_text = res["raw"]
    got = {r["ts_code"] for r in rows}
    missing = [c for c in universe if c not in got]
    if missing:
        res2 = quotes.fetch_quotes(
            missing, source="sina", batch=200, workers=args.workers, executor=executor
        )
        rows += res2["rows"]
        missing = sorted(set(universe) - {r["ts_code"] for r in rows})
        raw_text += "\n===SINA_FALLBACK===\n" + res2["raw"]

    raw_dir = RAW_DIR / date
    raw_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_dir / f"{label}.txt.gz", "wt", encoding="utf-8") as f:
        f.write(raw_text)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("未收到行情")
    stamp = df["quote_time"].astype(str).str.replace(r"\D", "", regex=True)
    stale = int((stamp.str[:8] != date).sum())
    df.insert(0, "snapshot_label", label)
    df.insert(1, "fetched_at", datetime.now().isoformat(timespec="milliseconds"))
    snap_dir = SNAP_DIR / date
    snap_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(snap_dir / f"{label}.parquet", index=False, compression="zstd")

    elapsed = time.time() - t0
    info = {
        "label": label,
        "rows": len(df),
        "missing": len(missing),
        "stale_date": stale,
        "failed_batches": res["failed"],
        "elapsed": round(elapsed, 2),
    }
    logger.info(
        "round %s rows=%d missing=%d failed=%d elapsed=%.2fs",
        label, len(df), len(missing), res["failed"], elapsed,
    )
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="09:15-09:25 集合竞价录盘器")
    ap.add_argument("--date", default=None, help="YYYYMMDD，默认今天")
    ap.add_argument("--now", action="store_true", help="立刻抓一轮（测试用，不等待）")
    ap.add_argument("--wait", action="store_true", help="等待到 09:14:50 开始（默认行为）")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--batch", type=int, default=100)
    args = ap.parse_args(argv)

    date = args.date or datetime.now().strftime("%Y%m%d")
    setup_logging(date)

    if args.now:
        universe = load_mainboard_universe()
        logger.info("测试模式：股票池 %d 只", len(universe))
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            info = run_round(universe, date, datetime.now().strftime("%H%M%S"), args, executor=ex)
        print(json.dumps(info, ensure_ascii=False))
        return 0

    if not is_trading_day(date):
        logger.info("%s 不是交易日，退出", date)
        return 0

    schedule = build_schedule(date)
    now = datetime.now()
    if now > schedule[-1] + timedelta(seconds=60):
        logger.info("%s 竞价时段已过，退出", date)
        return 0
    wake = schedule[0] - timedelta(seconds=10)
    if now < wake:
        logger.info("等待 %s 开始 ...", wake.strftime("%H:%M:%S"))
        time.sleep((wake - now).total_seconds())

    universe = load_mainboard_universe()
    logger.info("股票池 %d 只，共 %d 轮", len(universe), len(schedule))
    write_heartbeat(date, "running", 0, len(schedule), 0)

    executor = ThreadPoolExecutor(max_workers=args.workers)
    try:
        # 预热：提前建立 keep-alive 连接（不落盘），保证 09:15:00 第一轮就很快
        try:
            warm = quotes.fetch_quotes(
                universe, source="tencent", batch=args.batch, workers=args.workers, executor=executor
            )
            logger.info("预热完成 rows=%d elapsed=%.2fs", len(warm["rows"]), warm["elapsed"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("预热失败（不影响正式轮次）: %s", exc)

        done = 0
        for i, t in enumerate(schedule, start=1):
            now = datetime.now()
            if now > t + timedelta(seconds=25):
                logger.info("跳过 %s（已错过）", t.strftime("%H:%M:%S"))
                continue
            if now < t:
                time.sleep((t - now).total_seconds())
            try:
                info = run_round(universe, date, t.strftime("%H%M%S"), args, executor=executor)
                if not info["rows"] or info["missing"] or info["stale_date"] == info["rows"]:
                    raise RuntimeError(f"快照缺失，{info}")
                done += 1
                write_heartbeat(date, "running", i, len(schedule), info["rows"])
            except Exception as exc:  # noqa: BLE001
                logger.exception("round %s 失败: %s", t.strftime("%H:%M:%S"), exc)
                write_heartbeat(date, "error", i, len(schedule), 0, error=str(exc))
    finally:
        executor.shutdown(wait=False)

    if done != len(schedule):
        write_heartbeat(date, "partial", done, len(schedule), 0, error="存在失败或跳过的轮次")
        return 1
    write_heartbeat(date, "done", len(schedule), len(schedule), 0)
    logger.info("完成：%d/%d 轮", done, len(schedule))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
