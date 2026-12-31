"""Post-lock attribution only. Exclusions never enter model fitting or selection."""

import json, sys
from pathlib import Path
import pandas as pd
from dh.free_v4.thresholds import (
    BASELINE,
    GRID,
    tag,
    assemble,
    simulate,
    policy,
    END,
    largest,
    lock,
)


def report(root):
    record = json.loads((root / "lock.json").read_text())
    assert record == lock(root)
    d = root / "validation"
    names = [tag(BASELINE), record["winner"]]
    rules = {tag(k): ("frozen", k) for k in GRID if tag(k) in names}
    days, plans, args = assemble(d, END, rules, policy=policy)
    known = {("20251125", "603778.SH"), ("20260226", "002378.SZ")}
    orders = [
        pd.read_csv(d / n / "normal_orders.csv", dtype={"entry": str}) for n in names
    ]
    top = largest(orders[0])
    assert top == largest(orders[1]) and not top.intersection(known)
    rows = []
    for case, omit in [("known2", known), ("known2_and_top5", known | top)]:
        for stress in [False, True]:
            for n in names:
                info, _, t = simulate(
                    days, plan=plans[n], omit=omit, stress=stress, **args
                )
                assert not info["stale"] and not info["open_end"] and t.held.max() < 15
                rows.append(dict(name=n, case=case, stress=stress, **info))
    out = pd.DataFrame(rows)
    out.to_csv(d / "exclude.csv", index=False)
    print(out[["name", "case", "stress", "ret", "dd", "pnl1"]].to_string(index=False))
    for case in ("normal", "stress"):

        def leg(name):
            t = pd.read_csv(d / name / (case + "_orders.csv"))
            return (
                t[(t.side == "sell") & (t.leg == 1)]
                .groupby(["entry", "code"])
                .pnl.sum()
            )

        a, b = map(leg, names)
        added = b[b.index.difference(a.index)]
        print(
            case,
            len(added),
            added.sum(),
            len(a.index.difference(b.index)),
            b.reindex(a.index).sum() - a.sum(),
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
