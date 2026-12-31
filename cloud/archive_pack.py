"""Build a self-contained daily artifact and publish checksum last."""

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import zlib
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq
from dh.live import quotes

BASE = Path("data/cloud")
ROOT = BASE / "free_archive"


def publish(day, frame, cache, jobs, failed):
    if shutil.disk_usage(ROOT).free < 2_000_000_000:
        raise OSError("low disk")
    with TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp)
        report = dict(
            day=day,
            source="Tencent m1 lots x100, minute cumulative CNY differences",
            expected=len(jobs),
            failed=failed,
            partial={},
            rows=0,
            complete=0,
            excluded=sorted(set(frame.ts_code) - {j[2] for j in jobs}),
        )
        from realtime_free import include

        include(day, out, report)
        frame.to_parquet(out / "daily.parquet", index=False, compression="zstd")
        for name, cols in {
            "daily_basic": [
                "turnover",
                "pe_ttm",
                "float_mv",
                "total_mv",
                "pb",
                "volume_ratio",
            ],
            "stk_limit": ["limit_up", "limit_down"],
            "stock_st": ["st"],
        }.items():
            frame[["ts_code", "trade_date"] + cols].to_parquet(
                out / (name + ".parquet"), index=False
            )
        for name, path in [
            ("calendar", BASE / "free/calendar.parquet"),
        ]:
            if path.exists():
                shutil.copyfile(path, out / (name + ".parquet"))
        from archive_risk import risk

        risk(day, out, report)
        sector = sorted((ROOT / "industry/verified").glob("????????.parquet"))
        report["industry_date"] = None
        if sector and sector[-1].stem <= day:
            report["industry_date"] = sector[-1].stem
            shutil.copyfile(sector[-1], out / "sector.parquet")
        report["indices"] = []
        try:
            rows = quotes.fetch_quotes(["000001.SH", "399001.SZ", "399006.SZ"])["rows"]
            idx = pd.DataFrame(
                [r for r in rows if str(r.get("quote_time")).startswith(day)]
            )
            if len(idx):
                idx.to_parquet(out / "index_daily.parquet", index=False)
                report["indices"] = idx.ts_code.tolist()
        except Exception as exc:
            report["index_error"] = type(exc).__name__
        report["auction_snapshots"] = 0
        for path in sorted((BASE / "auction/snapshots" / day).glob("*.parquet")):
            shutil.copyfile(path, out / ("auction_" + path.name))
            report["auction_snapshots"] += 1
        import pyarrow as pa

        schema = pa.schema(
            [
                (n, pa.string() if i < 2 else pa.float64())
                for i, n in enumerate(
                    "ts_code trade_time open close high low vol amount".split()
                )
            ]
        )
        with pq.ParquetWriter(
            out / "stk_mins.parquet", schema, compression="zstd"
        ) as w:
            for start in range(0, len(jobs), 100):
                batch = []
                for _, _, code, _ in jobs[start : start + 100]:
                    if code in failed:
                        continue
                    rows = json.loads(zlib.decompress((cache / code).read_bytes()))
                    if len(rows) == 241:
                        report["complete"] += 1
                    else:
                        report["partial"][code] = len(rows)
                    report["rows"] += len(rows)
                    batch.extend(rows)
                if batch:
                    w.write_table(
                        pa.Table.from_arrays(
                            [
                                pa.array(x, type=f.type)
                                for x, f in zip(zip(*batch), schema)
                            ],
                            schema=schema,
                        )
                    )
        target = ROOT / (day + ".tar")
        if target.exists():
            with tarfile.open(target) as old:
                prior = json.load(old.extractfile("manifest.json"))
                if (
                    prior["rows"] > report["rows"]
                    or prior["complete"] > report["complete"]
                ):
                    raise ValueError("refusing coverage regression")
                for key in ["block", "reduce", "index_daily", "sector", "calendar"]:
                    name = key + ".parquet"
                    if name not in old.getnames():
                        continue
                    if key == "index_daily":
                        if set(prior["indices"]) <= set(report["indices"]):
                            continue
                        report["indices"] = prior["indices"]
                    elif (out / name).exists():
                        continue
                    elif key in ("block", "reduce"):
                        report["risk"][key] = prior["risk"][key]
                    elif key == "sector":
                        report["industry_date"] = prior["industry_date"]
                    report.setdefault("retained", []).append(key)
                    (out / name).write_bytes(old.extractfile(name).read())
        (out / "manifest.json").write_text(json.dumps(report, sort_keys=True))
        temp = target.with_suffix(".tmp")
        with tarfile.open(temp, "w") as tar:
            for p in sorted(out.iterdir()):
                tar.add(p, arcname=p.name)
        digest = hashlib.sha256()
        with temp.open("rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                digest.update(block)
        temp.replace(target)
        checksum = target.with_suffix(".sha256.tmp")
        checksum.write_text(digest.hexdigest() + "  " + target.name + "\n")
        checksum.replace(target.with_suffix(".sha256"))
        print(
            day,
            report["rows"],
            report["complete"],
            len(failed),
            report["industry_date"],
            report["indices"],
        )
