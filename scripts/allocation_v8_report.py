"""Post-lock V8 diagnostics: shared exclusions, matched trades and subsets."""

import sys
from itertools import combinations
from math import factorial
from pathlib import Path
import pandas as pd
from dh.free_v4.allocation import RULES, load, settings, order, replay_complete, largest


def attribution(results):
    out = []
    for case in ["normal", "stress"]:
        values = {frozenset(row.legs): row.ret for row in results if row.case == case}
        values[frozenset()] = 0.0
        for leg in "123":
            phi = sum(
                factorial(len(s)) * factorial(2 - len(s)) / 6 * (values[s | {leg}] - v)
                for s, v in values.items()
                if leg not in s
            )
            out.append(dict(case=case, leg=leg, contribution=phi))
        assert (
            abs(
                sum(r["contribution"] for r in out if r["case"] == case)
                - values[frozenset("123")]
            )
            < 1e-9
        )
    return pd.DataFrame(out)


def compare(dest):
    days, sets, args = load("validation")
    x = sets["base"]
    rows = []
    for n in range(1, 4):
        for legs in combinations("123", n):
            p = x[x.decision.isin([{"1": 0, "2": 35, "3": 60}[k] for k in legs])]
            for case in ["normal", "stress"]:
                info, _, _ = replay_complete(
                    days, settings(args, RULES["strict"]), p, case == "stress", ()
                )
                rows.append(dict(legs="".join(legs), case=case, **info))
    df = pd.DataFrame(rows)
    df.to_csv(dest / "subsets.csv", index=False)
    print(df.pivot(index="legs", columns="case", values="ret"))
    phi = attribution(list(df.itertuples()))
    phi.to_csv(dest / "contributions.csv", index=False)
    print(phi)
    top = largest(pd.read_csv(dest / "V6/normal_orders.csv", dtype={"entry": str}))
    omit = top | {("20251125", "603778.SH"), ("20260226", "002378.SZ")}
    assert len(omit) == 7
    rows = []
    for name, r in RULES.items():
        p = order(sets["dual" if r.both else "base"], r)
        for stress in [False, True]:
            info, _, _ = replay_complete(days, settings(args, r), p, stress, omit)
            rows.append(dict(name=name, stress=stress, **info))
    df = pd.DataFrame(rows)
    df.to_csv(dest / "seven.csv", index=False)
    print(df.pivot(index="name", columns="stress", values="ret"))

    def trades(k):
        t = pd.read_csv(dest / k / "normal_orders.csv")
        return t[t.side == "sell"].groupby(["entry", "code", "leg"]).pnl.sum()

    rows = []
    for parent, child in [
        ("V6", "strict"),
        ("strict", "second"),
        ("strict", "dual"),
        ("strict", "flat30"),
    ]:
        a, b = trades(parent), trades(child)
        for change, delta in [
            ("added", b[b.index.difference(a.index)]),
            ("removed", -a[a.index.difference(b.index)]),
            ("shared", (b - a).dropna()),
        ]:
            for leg, g in delta.groupby(level=2):
                rows.append(
                    dict(
                        parent=parent,
                        child=child,
                        change=change,
                        leg=leg,
                        n=len(g),
                        delta=g.sum(),
                        positive=int((g > 0).sum()),
                    )
                )
    pd.DataFrame(rows).to_csv(dest / "changes.csv", index=False)


if __name__ == "__main__":
    compare(Path(sys.argv[1]) / "validation")
