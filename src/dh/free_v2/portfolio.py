"""Frozen V2 policy. Confirmation is opt-in, never used to fit the baseline."""

import sys
from pathlib import Path
import pandas as pd
from dh.free_hold.account import gates, plans
from dh.free_hold.rules import from_snapshot, select
from .risk import asof

K = ["ts_code", "dt"]
MASK = ["discount", "reduced", "abnormal"]


def canonical(m):
    # Normalized chain products differ at machine precision across SQL partition sizes.
    return from_snapshot(
        m.round({k: 10 for k in ["ma10", "ma20", "change10", "change5", "gain", "gap"]})
    )


def veto(plan, events, cal, fields=MASK):
    bad = events.loc[events[list(fields)].any(axis=1), ["ts_code", "prev"]].merge(
        cal[["dt", "prev"]], on="prev"
    )
    return plan[
        plan.decision.eq(0)
        | ~pd.MultiIndex.from_frame(plan[K]).isin(pd.MultiIndex.from_frame(bad[K]))
    ]


def archive(root, name):
    return pd.read_parquet(root / "em" / name / "2025-06-01_2026-12-25/rows.parquet")


def build(out, root, confirm=False):
    read = lambda k: pd.read_parquet(out / (k + ".parquet"))
    h, cal = read("history"), read("cal")
    flags = gates(h, read("index"), cal)
    m = canonical(read("morning").query("dt>='20250701'"))
    if confirm:
        ranked = read("ranked")
        m = ranked.assign(leader=ranked.total)
    plan = plans(
        read("qq/first"), select(m, "surge"), read("breakout/ten"), flags, industry=True
    )
    if not confirm:
        plan.to_parquet(out / "before.parquet")
        indices = read("indices")
        for market in ["SH", "SZ"]:
            if set(cal.dt) - set(indices.loc[indices.market == market, "dt"]):
                raise ValueError("missing index")
        events = asof(cal, h, indices, archive(root, "block"), archive(root, "reduce"))
        events.to_parquet(out / "events.parquet")
        print(events[MASK].sum())
    else:
        events = read("events")
    result = veto(plan, events, cal)
    print("before/after", len(plan), len(result))
    for tag in ["breakout", "feb"]:
        ten = read(tag + "/ten")
        for split in [True, False]:
            alt = plans(
                read("qq/first"),
                select(m, "surge"),
                ten,
                flags,
                industry=True,
                original=split,
            )
            veto(alt, events, cal).to_parquet(
                out / f"policy_{tag}_{int(split)}_{int(confirm)}.parquet"
            )
    result.to_parquet(out / ("confirm.parquet" if confirm else "V2.parquet"))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), "confirm" in sys.argv)
