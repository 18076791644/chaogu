"""Frozen Rank gate. Vary only the first-board rules, before portfolio replay."""

import json
import sys
from itertools import product
from pathlib import Path
import pandas as pd
from dh.free_hold.account import plans
from dh.free_v2.portfolio import veto
from dh.free_v3.model import KEY, DEV, END, START, read
from dh.free_v3.replay import assemble, simulate, digest
from .prior import BASE
from .ablation import concentration
from .rank import variant
from .heads import aligned

SOURCE = BASE.parent / "leg1_r5"
GRID = list(product((80, 75, 70), (2, 1, 0), (True, False), (2, 0)))
BASELINE = GRID[0]
# Single changes, interaction of gain and premium, all relaxed, original cutoffs.
CHECKS = [
    BASELINE,
    (70, 2, True, 2),
    (80, 0, True, 2),
    (80, 2, False, 2),
    (80, 2, True, 0),
    (70, 0, True, 2),
    (70, 0, False, 2),
    (70, 0, False, 0),
    # Other development ties, fixed before validation.
    (75, 1, False, 2),
    (80, 0, False, 2),
    (80, 1, False, 2),
]


def tag(rule):
    g, p, t, r = rule
    return f"G{g}P{p}T{int(t)}R{r}"


def policy(cfg, a, best, b, flags, events, cal, ctx):
    _, (gain, premium, trap, prior) = cfg
    eligible = a[(a.p_prior > prior / 1000) & (a.p_premium > premium / 1000)]
    p = plans(eligible, best, b, flags, gain=gain / 1000, industry=True, original=True)
    p = veto(p, events, cal)
    checks = p.merge(ctx[KEY + ["trap"]], on=KEY, how="left", validate="1:1")
    allowed = ~checks.trap.fillna(True) | (checks.decision.eq(0) & (not trap))
    return checks.loc[allowed, p.columns]


def prepare(dest, end):
    src = SOURCE / dest.name
    base = read(
        "Day5_chips/scores", end, root=BASE.parent / "leg1_r3" / dest.name
    ).reset_index(drop=True)
    s = aligned(base, read("rank", end, root=src)).uniform
    # Rank below the median always fails, including when the prior cutoff is zero.
    mask = variant(base.assign(p_prior=1.0), s, True, False).p_prior.gt(0)
    folder = dest / "frozen"
    folder.mkdir()
    base[mask].to_parquet(folder / "scores.parquet", index=False)
    read("context", end, START, root=src).to_parquet(
        dest / "context.parquet", index=False
    )


def choose(df):
    x = df.pivot(index="name", columns="case", values="ret")
    assert set(x.columns) == {"normal", "stress"} and x.notna().all().all()
    score = (x - x.loc[tag(BASELINE)]).min(axis=1)
    stats = df.groupby("name")[["closed", "without_best", "dd"]].min()
    stats["floor"] = score
    stats["enough"] = stats.closed >= 3
    return (
        stats.drop(tag(BASELINE))
        .sort_values(["enough", "floor", "without_best", "dd"], ascending=False)
        .index[0]
    )


def lock(root):
    table = root / "dev/audit.csv"
    return dict(
        cut=DEV,
        winner=choose(pd.read_csv(table)),
        diagnostics=[tag(x) for x in CHECKS],
        script=digest(Path(__file__)),
        audit=digest(table),
        scores=digest(root / "dev/frozen/scores.parquet"),
    )


def largest(t):
    return set(
        t[t.side == "sell"].groupby(["entry", "code"]).pnl.sum().nlargest(5).index
    )


def replay(dest, rules, dev):
    end = DEV if dev else END
    configs = {tag(k): ("frozen", k) for k in rules}
    days, sets, args = assemble(dest, end, configs, policy=policy)
    assert days[-1] == end
    if not dev:
        ref = SOURCE / "validation/uniform_gate"
        pd.testing.assert_frame_equal(
            sets[tag(BASELINE)].reset_index(drop=True),
            pd.read_parquet(ref / "plan.parquet").reset_index(drop=True),
        )
    rows = []
    common = set()
    for name, plan in sets.items():
        gain, premium, trap, prior = configs[name][1]
        if not dev:
            folder = dest / name
            folder.mkdir()
            plan.to_parquet(folder / "plan.parquet", index=False)
        own = set()
        cases = (
            ["normal", "stress"]
            if dev
            else ["normal", "stress", "omit5", "restart2026", "same5"]
        )
        for case in cases:
            sessions = [d for d in days if d > DEV] if case == "restart2026" else days
            omit = own if case == "omit5" else common if case == "same5" else ()
            info, v, t = simulate(
                sessions, plan=plan, stress=case == "stress", omit=omit, **args
            )
            if info["stale"] or t.held.max() >= 15:
                raise ValueError(name)
            if not dev:
                assert not info["open_end"] and abs(info["unrealized"]) < 1e-5
                if case == "normal":
                    own = largest(t)
                    if name == tag(BASELINE):
                        common = own
                        assert len(common) == 5
                for kind, data in [("nav", v), ("orders", t)]:
                    f = f"{case}_{kind}.csv"
                    data.to_csv(folder / f, index=False)
                    if name == tag(BASELINE) and case != "same5":
                        pd.testing.assert_frame_equal(
                            pd.read_csv(folder / f),
                            pd.read_csv(ref / f),
                            check_exact=True,
                        )
            rows.append(
                dict(
                    name=name,
                    case=case,
                    gain=gain / 1000,
                    premium=premium / 1000,
                    trap=trap,
                    prior=prior / 1000,
                    **info,
                    **concentration(t),
                )
            )
    return pd.DataFrame(rows)


def main(root, stage):
    dest = root / stage
    record = root / "lock.json"
    dev = stage == "dev"
    if dev:
        root.mkdir()
        rules = GRID
    elif stage == "validation":
        data = lock(root)
        if data != json.loads(record.read_text()):
            raise ValueError("development changed")
        rules = list(
            dict.fromkeys(CHECKS + [r for r in GRID if tag(r) == data["winner"]])
        )
    else:
        raise ValueError(stage)
    dest.mkdir()
    prepare(dest, DEV if dev else END)
    df = replay(dest, rules, dev)
    df.to_csv(dest / "audit.csv", index=False)
    if dev:
        record.write_text(json.dumps(lock(root), indent=2))
    print(record.read_text())
    print(df.pivot(index="name", columns="case", values="ret").round(5).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
