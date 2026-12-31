"""V8: fixed V6 signals, causal order windows and three-leg budget experiments."""

from pathlib import Path
from dataclasses import dataclass
import json, sys
import pandas as pd
from dh.free_hold.account import Budget, plans
from dh.free_v2.portfolio import veto
from dh.free_v3.model import KEY, DEV, END
from dh.free_v3.replay import assemble, digest
from dh.sim.minute_fills import WindowRules
from .thresholds import largest
from .v7 import CONTROL, replay_complete


@dataclass(frozen=True)
class Rule:
    both: bool = False
    second: bool = False
    release: bool = True
    cash: bool = True
    reserve: float = 0
    sizing: str = "base"
    drop: int = -1


RULES = {
    "V6": Rule(release=False, cash=False),
    "swap": Rule(second=True, release=False, cash=False),
    "release": Rule(cash=False),
    "cash": Rule(release=False),
    "strict": Rule(),
    "second": Rule(second=True),
    "dual": Rule(both=True),
    "dual_second": Rule(both=True, second=True),
    "dual_reserve": Rule(both=True, reserve=0.20),
    "flat20": Rule(sizing="flat20"),
    "flat30": Rule(sizing="flat30"),
    "small1": Rule(sizing="small1"),
    "small2": Rule(sizing="small2"),
    "small3": Rule(sizing="small3"),
    "large3": Rule(sizing="large3"),
    "brake": Rule(sizing="brake"),
    "no1": Rule(drop=0),
    "no2": Rule(drop=35),
    "no3": Rule(drop=60),
}
CANDIDATES = [
    "second",
    "dual",
    "dual_second",
    "dual_reserve",
    "flat20",
    "flat30",
    "small1",
    "small2",
    "small3",
    "large3",
    "brake",
]


def sizing(mode):
    class Allocation(Budget):
        def weight(self, code, d, dd):
            base = super().weight(code, d, dd)
            leg = self.extra.get((code, d), 0)
            if mode == "flat20":
                return 0.20
            if mode == "flat30":
                return 0.30
            if mode == "small1" and leg == 0:
                return base * 0.5
            if mode == "small2" and leg == 35:
                return 0.20
            if mode == "small3" and leg == 60:
                return 0.10
            if mode == "large3" and leg == 60:
                return 0.30
            if mode == "brake" and leg and dd <= -0.05:
                return base * 0.5
            return base

    return Allocation


def policy(cfg, a, best, b, flags, events, cal, ctx):
    p = plans(
        a[(a.p_prior > 0.002) & (a.p_premium > 0)],
        best,
        b,
        flags,
        gain=0.075,
        industry=True,
        original=True,
        both_windows=cfg[1],
    )
    p = veto(p, events, cal)
    c = p.merge(ctx[KEY + ["trap"]], on=KEY, how="left", validate="1:1")
    return c.loc[c.decision.eq(0) | ~c.trap.fillna(True), p.columns]


def order(p, rule):
    x = p[p.decision != rule.drop]
    if rule.second:
        return pd.concat([x[x.decision == 35], x[x.decision != 35]])
    return x


def settings(args, r):
    return dict(
        args,
        budget_factory=sizing(r.sizing),
        window_rules=WindowRules(r.release, r.cash, r.reserve),
    )


def load(stage):
    days, sets, args = assemble(
        CONTROL / stage,
        DEV if stage == "dev" else END,
        {k: ("frozen", k == "dual") for k in ("base", "dual")},
        policy=policy,
    )
    if stage == "validation":
        pd.testing.assert_frame_equal(
            sets["base"].reset_index(drop=True),
            pd.read_parquet(CONTROL / stage / "G75P0T0R2/plan.parquet").reset_index(
                drop=True
            ),
        )
    for minute in [0, 35]:

        def picks(name):
            return sets[name].loc[sets[name].decision.eq(minute)].reset_index(drop=True)

        pd.testing.assert_frame_equal(picks("base"), picks("dual"))
    return days, sets, args


def stats(t):
    out = {}
    for i in (1, 2, 3):
        b = t[(t.side == "buy") & (t.leg == i)]
        out[f"blocked{i}"] = b.status.eq("held_or_full").sum()
        out[f"cashlot{i}"] = b.status.eq("cash_or_lot").sum()
        out[f"amount{i}"] = b.amount.sum()
        out[f"reserved{i}"] = b.status.eq("reserved_slot").sum()
    return out


def audit(dest):
    stage = dest.name
    days, sets, args = load(stage)
    dev = stage == "dev"
    rows = []
    common = ()
    for name, r in RULES.items():
        p = order(sets["dual" if r.both else "base"], r)
        folder = dest / name
        folder.mkdir()
        p.to_parquet(folder / "plan.parquet", index=False)
        own = ()
        for case in (
            ["normal", "stress"]
            if dev
            else ["normal", "stress", "same5", "omit5", "restart2026"]
        ):
            sessions = [d for d in days if d > DEV] if case == "restart2026" else days
            info, v, t = replay_complete(
                sessions,
                settings(args, r),
                p,
                case == "stress",
                own if case == "omit5" else common if case == "same5" else (),
            )
            if case == "normal":
                own = largest(t)
                if name == "V6":
                    common = own
            assert (v.cash >= -1e-6).all() and v.positions.max() <= 5
            for kind, data in [("orders", t), ("nav", v)]:
                file = f"{case}_{kind}.csv"
                data.to_csv(folder / file, index=False)
                if not dev and name == "V6":
                    pd.testing.assert_frame_equal(
                        pd.read_csv(folder / file),
                        pd.read_csv(CONTROL / stage / "G75P0T0R2" / file),
                        check_exact=True,
                    )
            rows.append(dict(name=name, case=case, **info, **stats(t)))
    df = pd.DataFrame(rows)
    df.to_csv(dest / "audit.csv", index=False)
    print(df.pivot(index="name", columns="case", values="ret").round(5).to_string())


def lock(root):
    table = root / "dev/audit.csv"
    df = pd.read_csv(table)
    x = df.pivot(index="name", columns="case", values="ret")
    dd = df.groupby("name").dd.min()
    diff = x.loc[CANDIDATES] - x.loc["strict"]
    score = diff.min(axis=1)
    return dict(
        cut=DEV,
        winner=score.idxmax(),
        floor=score.max(),
        risk_lead=(x.loc[CANDIDATES].min(axis=1) / dd.loc[CANDIDATES].abs()).idxmax(),
        variants=list(RULES),
        table=digest(table),
        source=digest(Path(__file__)),
        engine=digest(Path(__file__).parents[1] / "sim/minute_fills.py"),
        account=digest(Path(__file__).parents[1] / "free_hold/account.py"),
    )


def main(root, stage):
    record = root / "lock.json"
    if stage == "dev":
        root.mkdir()
    elif stage != "validation" or json.loads(record.read_text()) != lock(root):
        raise ValueError("invalid stage or development lock")
    dest = root / stage
    dest.mkdir()
    audit(dest)
    if stage == "dev":
        record.write_text(json.dumps(lock(root), indent=2))
    print(record.read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
