"""Collect point-in-time Tencent quotes independently of any strategy or order logic."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import time

import pandas as pd

CN = timezone(timedelta(hours=8))
ROOT = Path("data/cloud/free_archive/realtime")
INDEX = ["000001.SH", "399001.SZ", "399006.SZ"]
SLOTS = tuple(
    f"{m//60:02}{m%60:02}"
    for m in [*range(555, 566), 569, *range(570, 691), *range(780, 901)]
)


def now():
    return datetime.now(CN)


def save_snapshot(folder, slot, expected, response, started, received):
    # Keep stale rows for diagnosis. A row is usable only after received_at.
    frame = pd.DataFrame(response["rows"])
    if frame.empty or frame.ts_code.duplicated().any():
        raise ValueError("empty or duplicate quotes")
    frame = (
        frame.set_index("ts_code")
        .reindex(expected)
        .rename_axis("ts_code")
        .reset_index()
    )
    stamp = pd.to_datetime(frame.quote_time, format="%Y%m%d%H%M%S", errors="coerce")
    frame["age_sec"] = (received.replace(tzinfo=None) - stamp).dt.total_seconds()
    frame["fresh"] = frame.age_sec.between(0, 20) & stamp.dt.strftime("%Y%m%d").eq(
        started.strftime("%Y%m%d")
    )
    frame["slot"] = slot
    frame["received_at"] = received.isoformat()
    frame["started_at"] = started.isoformat()
    report = dict(
        slot=slot,
        expected=len(expected),
        received=int(frame.source.notna().sum()),
        fresh=int(frame.fresh.sum()),
        missing=frame.loc[frame.source.isna(), "ts_code"].tolist(),
        fresh_indices=frame.loc[
            frame.fresh & frame.ts_code.isin(INDEX), "ts_code"
        ].tolist(),
        failed_batches=response["failed"],
        at=received.isoformat(),
    )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (slot + ".parquet")
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(".part")
    frame.to_parquet(temp, index=False, compression="zstd")
    meta = path.with_suffix(".json.tmp")
    meta.write_text(json.dumps(report))
    meta.replace(path.with_suffix(".json"))
    temp.replace(path)
    return report


def capture(folder, slot, expected, pool):
    from dh.live import quotes

    if shutil.disk_usage(".").free < 2_000_000_000:
        raise OSError("low disk")
    started = now()
    result = quotes.fetch_quotes(expected, batch=100, executor=pool, timeout=4)
    received = now()
    if slot != "probe" and (
        started.strftime("%H%M") != slot
        or received.strftime("%Y%m%d%H%M") != started.strftime("%Y%m%d%H%M")
    ):
        raise ValueError("crossed minute")
    report = save_snapshot(folder, slot, expected, result, started, received)
    print(
        received.isoformat(),
        slot,
        report["received"],
        len(expected),
        report["fresh"],
        report["failed_batches"],
        flush=True,
    )


def include(day, out, report):
    folder = ROOT / day
    stats = {}
    for slot in SLOTS:
        p = folder / (slot + ".parquet")
        if p.exists():
            stats[slot] = json.loads(p.with_suffix(".json").read_text())
            os.link(p, out / ("realtime_" + p.name))
    report["realtime"] = dict(
        saved=len(stats), expected=len(SLOTS), missing=sorted(set(SLOTS) - set(stats))
    )
    (out / "realtime.json").write_text(json.dumps(stats))


def main(probe=False):
    import free_mode

    day = now().strftime("%Y%m%d")
    if not probe:
        try:
            opened = free_mode.previous(day)[1]
        except ValueError:
            # Never write to the trading calendar. Preserve observations on unknown dates.
            print(day, "calendar unavailable", flush=True)
            opened = True
        if not opened:
            return
    codes = set(free_mode.codes())
    try:
        codes.update(free_mode.universe(day))
    except ValueError:
        print(day, "prior session unavailable", flush=True)
    codes = sorted(codes)
    if len(codes) < 2500:
        raise ValueError("small universe")
    expected = codes + INDEX
    with ThreadPoolExecutor(6) as pool:
        if probe:
            return capture(
                ROOT / "checks" / now().strftime("%Y%m%d%H%M%S"),
                "probe",
                expected,
                pool,
            )
        folder = ROOT / day
        for slot in SLOTS:
            at = datetime.strptime(day + slot, "%Y%m%d%H%M").replace(
                tzinfo=CN
            ) + timedelta(seconds=2)
            if (folder / (slot + ".parquet")).exists() or now() >= at + timedelta(
                seconds=45
            ):
                continue
            time.sleep(max(0, (at - now()).total_seconds()))
            for attempt in range(2):
                if now() >= at + timedelta(seconds=45):
                    break
                try:
                    capture(folder, slot, expected, pool)
                    break
                except Exception as exc:
                    print(day, slot, type(exc).__name__, str(exc)[:80], flush=True)
                    time.sleep(3)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:] == ["--probe"])
