"""Apply the already locked V8 account rules to all six archived V7 signals."""

import json, sys
from pathlib import Path
import pandas as pd
from dh.free_v4.allocation import RULES, settings, order, stats, largest
from dh.free_v4.v7 import (
    NAMES,
    first,
    plans,
    veto,
    KEY,
    DEV,
    END,
    assemble,
    digest,
    simulate,
)
from dh.free_v3.model import db, STATE, START

SOURCE = Path("../audit_free/leg1_v7_full")
VERSIONS = NAMES[1:]


def policy(cfg, a, best, b, flags, events, cal, ctx):
    _, name, both = cfg
    extra = plans(
        a.iloc[:0],
        best,
        b,
        flags,
        gain=0.075,
        industry=True,
        original=True,
        both_windows=both,
    )
    p = pd.concat([first(a, name).assign(decision=0), extra]).drop_duplicates(KEY)
    p = veto(p, events, cal)
    checks = p.merge(ctx[KEY + ["trap"]], on=KEY, how="left", validate="1:1")
    return checks.loc[checks.decision.eq(0) | ~checks.trap.fillna(True), p.columns]


def complete(days, p, args, stress, omit, extended, end):
    while True:
        info, v, t = simulate(days, plan=p, stress=stress, omit=omit, **args)
        missing = set(t.loc[t.held >= 15, "code"]) - extended
        if not missing:
            return info, v, t
        with db() as c:
            c.register("codes", pd.DataFrame({"ts_code": sorted(missing)}))
            c.read_parquet(str(STATE / "bars.parquet")).create_view("bars")
            bars = c.execute(
                "select * from bars semi join codes using(ts_code) where dt between ? and ? and minute_no between 31 and 41",
                [START, end],
            ).df()
            for r in bars.itertuples():
                args["paths"].setdefault((r.ts_code, r.dt), {})[r.minute_no] = r
        extended.update(missing)


def audit(dest):
    dev = dest.name == "dev"
    end = DEV if dev else END
    src = SOURCE / dest.name
    configs = {(k, b): ("models", k, b) for k in VERSIONS for b in [False, True]}
    days, sets, args = assemble(src, end, configs, policy=policy)
    rows = []
    extended = set()
    for k in VERSIONS:
        old = src / k
        pd.testing.assert_frame_equal(
            sets[k, False].reset_index(drop=True),
            pd.read_parquet(old / "plan.parquet").reset_index(drop=True),
        )
        for b in [False, True]:
            a = sets[k, b]
            morning = a[a.decision != 60].reset_index(drop=True)
            if b:
                pd.testing.assert_frame_equal(morning, base_morning)
            else:
                base_morning = morning
        common = largest(pd.read_csv(old / "normal_orders.csv", dtype={"entry": str}))
        for key, r in RULES.items():
            name = "original" if key == "V6" else key
            p = order(sets[k, r.both], r)
            own = ()
            for case in (
                ["normal", "stress"]
                if dev
                else ["normal", "stress", "restart2026", "omit5", "same5"]
            ):
                sessions = (
                    [d for d in days if d > DEV] if case == "restart2026" else days
                )
                omit = own if case == "omit5" else common if case == "same5" else ()
                info, v, t = complete(
                    sessions,
                    p,
                    settings(args, r),
                    case == "stress",
                    omit,
                    extended,
                    end,
                )
                if case == "normal":
                    own = largest(t)
                assert v.positions.max() <= 5 and v.cash.min() >= -1e-6
                assert (
                    abs(
                        sum(info[f"pnl{i}"] for i in (1, 2, 3))
                        + info["unrealized"]
                        - 50000 * info["ret"]
                    )
                    < 0.01
                )
                if name == "original" or case == "normal":
                    folder = dest / k / name
                    folder.mkdir(parents=True, exist_ok=True)
                    for kind, df in [("nav", v), ("orders", t)]:
                        path = folder / f"{case}_{kind}.csv"
                        df.to_csv(path, index=False)
                        if name == "original" and case != "same5":
                            pd.testing.assert_frame_equal(
                                pd.read_csv(path),
                                pd.read_csv(old / path.name),
                                check_exact=True,
                            )
                rows.append(dict(version=k, rule=name, case=case, **info, **stats(t)))
        print(k, len(rows), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(dest / "audit.csv", index=False)
    print(
        frame[frame.case == "normal"]
        .pivot(index="rule", columns="version", values="ret")
        .mul(100)
        .round(2)
        .to_string()
    )


def lock(root):
    rules = json.loads(Path("docs/allocation-v8-lock.json").read_text())
    assert rules["variants"] == list(RULES)
    return dict(
        versions=VERSIONS,
        cut=DEV,
        rules=rules["variants"],
        source=digest(Path(__file__)),
        dev=digest(root / "dev/audit.csv"),
        v7=digest(Path("docs/leg1-v7-lock.json")),
        v8=digest(Path("docs/allocation-v8-lock.json")),
    )


if __name__ == "__main__":
    root, stage = Path(sys.argv[1]), sys.argv[2]
    record = root / "lock.json"
    if stage == "dev":
        root.mkdir()
    elif stage != "validation" or json.loads(record.read_text()) != lock(root):
        raise ValueError("lock mismatch")
    dest = root / stage
    dest.mkdir()
    audit(dest)
    if stage == "dev":
        record.write_text(json.dumps(lock(root), indent=2))
