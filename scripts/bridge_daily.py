"""Append a current SW snapshot and fetch the last 20 calendar days of free disclosures."""

from pathlib import Path
import sys, pandas as pd
from dh.free_v2 import sector
from dh.route_b.collect import download


def update(root, seed, prev):
    if prev > sector.today():
        raise ValueError("future session")
    try:
        vintage, old = sector.snapshot(root, sector.today())
    except LookupError:
        vintage, old = None, pd.read_parquet(seed)
    if vintage != sector.today():
        try:
            x, day = sector.collect(root)
            sector.publish(root, x, old, day)
        except Exception as err:
            print("SW refresh failed", err)
            if vintage is None:
                raise
    # Today's observation can only inform later sessions.
    print("latest verified", sector.snapshot(root, sector.today())[0])
    day = pd.Timestamp(prev)
    for name in ["block", "reduce"]:
        download(
            root / "em",
            name,
            (day - pd.Timedelta(days=20)).date().isoformat(),
            day.date().isoformat(),
        )


if __name__ == "__main__":
    update(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
