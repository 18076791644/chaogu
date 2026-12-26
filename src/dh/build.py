# -*- coding: utf-8 -*-
"""P1 数据构建入口。

用法：
    python src/dh/build.py coverage   # 覆盖质量报告 -> data/derived/coverage.md / .json
    python src/dh/build.py events     # 涨停事件表 -> data/derived/limit_events.parquet
    python src/dh/build.py regime     # 情绪周期   -> data/derived/regime_daily.parquet
    python src/dh/build.py all
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dh.data.coverage import build_coverage, write_coverage_report  # noqa: E402
from dh.data.limit_events import build_limit_events  # noqa: E402
from dh.regime.engine import build_regime  # noqa: E402
from dh.research.recall_test import run_recall_test  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TigerBoard 猎龙台 P0/P1 构建入口")
    ap.add_argument("what", nargs="?", default="all",
                    choices=["coverage", "events", "regime", "recall", "all"])
    args = ap.parse_args(argv)
    t0 = time.time()

    if args.what in ("coverage", "all"):
        rows = build_coverage()
        jp, mp = write_coverage_report(rows)
        print(f"[coverage] {len(rows)} tables -> {mp} ({time.time() - t0:.1f}s)")
    if args.what in ("events", "all"):
        df = build_limit_events()
        print(f"[limit_events] shape={df.shape} ({time.time() - t0:.1f}s)")
    if args.what in ("regime", "all"):
        df = build_regime()
        vc = df["state"].value_counts().to_dict()
        print(f"[regime_daily] shape={df.shape} states={vc} ({time.time() - t0:.1f}s)")
    if args.what in ("recall", "all"):
        r = run_recall_test()
        print(
            f"[recall] monsters={r['n_monster_streaks']} "
            f"first_board(pool_3)={r['first_board']['pool_3']['recall']:.1%} "
            f"second_board(pool_3)={r['second_board']['pool_3']['recall']:.1%} "
            f"({time.time() - t0:.1f}s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
