"""Daily observation worker. Start before 09:14 local China time, once per session."""

import argparse
from datetime import datetime
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dh.pulse import service, forward
from dh.live import monitor, auction_recorder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--external-recorder",
        action="store_true",
        help="Use an already running auction recorder",
    )
    args = parser.parse_args()
    now = datetime.now(monitor.CN)
    if datetime.now().astimezone().utcoffset() != now.utcoffset():
        raise RuntimeError("Recorder requires UTC+08 host clock")
    day = now.strftime("%Y%m%d")
    if not auction_recorder.is_trading_day(day) or now.strftime("%H%M") > "0940":
        print("Outside morning session")
        return 0
    release = service.current()
    prior = forward.prepare(day)
    print(day, len(prior), "prepared", flush=True)
    if not args.external_recorder:
        auction_recorder.main(["--wait", "--date", day])
    failures = 0
    for minute in [35, 40]:
        target = now.replace(hour=9, minute=minute, second=3, microsecond=0)
        delay = (target - datetime.now(monitor.CN)).total_seconds()
        if delay < -50:
            print("Missed", target)
            failures += 1
            continue
        time.sleep(max(delay, 0))
        try:
            rows, mood = forward.capture(release)
            print(len(rows), mood.to_json(orient="records"), flush=True)
        except Exception as exc:
            print("Capture failed", minute, str(exc), file=sys.stderr)
            failures += 1
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
