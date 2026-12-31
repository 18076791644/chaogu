"""V7 retrospective stress tests. No feedback into the six decision rules."""

from pathlib import Path
import sys
import pandas as pd
from dh.free_v4.v7 import NAMES, END, assemble, policy, replay_complete, largest


def report(dest):
    days, sets, args = assemble(
        dest, END, {k: ("models", k) for k in NAMES}, policy=policy
    )
    known = {("20251125", "603778.SH"), ("20260226", "002378.SZ")}
    top = largest(pd.read_csv(dest / "V6/normal_orders.csv", dtype={"entry": str}))
    rows = []
    for name, p in sets.items():
        for case, omit in [("two", known), ("seven", known | top)]:
            for stress in (False, True):
                info, v, t = replay_complete(days, args, p, stress, omit)
                rows.append(dict(name=name, case=case, stress=stress, **info))
    df = pd.DataFrame(rows)
    df.to_csv(dest / "exclude.csv", index=False)
    print(df.pivot(index="name", columns=["case", "stress"], values="ret"))


if __name__ == "__main__":
    report(Path(sys.argv[1]) / "validation")
