"""Post-lock comparison on common exclusion lists from normal account replays."""

from pathlib import Path
import sys
import pandas as pd
from dh.free_v3.replay import assemble, simulate, END
from .prior import CFG


def compare(dest):
    names = ["Day5", "uniform_gate"]
    days, plans, args = assemble(dest, END, {k: ("scores_" + k, *CFG) for k in names})
    exclusions = {}
    for k in names:
        t = pd.read_csv(dest / k / "normal_orders.csv", dtype={"entry": str})
        exclusions[k] = set(
            t[t.side == "sell"].groupby(["entry", "code"]).pnl.sum().nlargest(5).index
        )
    exclusions["union"] = set.union(*exclusions.values())
    rows = []
    for origin, omit in exclusions.items():
        for k in names:
            info, _, t = simulate(days, plan=plans[k], omit=omit, **args)
            assert not info["stale"] and not info["open_end"] and t.held.max() < 15
            if k == origin:
                audit = pd.read_csv(dest / "results.csv")
                target = audit[(audit.name == k) & (audit.case == "omit5")].ret.item()
                assert abs(info["ret"] - target) < 1e-10
            rows.append(dict(origin=origin, count=len(omit), name=k, **info))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = Path(sys.argv[1]) / "validation"
    df = compare(d)
    print(df[["origin", "count", "name", "ret", "dd", "pnl1"]])
    df.to_csv(d / "common.csv", index=False)
