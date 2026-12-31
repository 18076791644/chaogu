"""Leg 2 placebo. Freeze gates and other legs, sample before the no-refill veto."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from dh.free_v2.portfolio import veto
from dh.free_v3.model import KEY, END
from dh.free_v3.replay import assemble
from dh.free_v4.allocation import RULES, settings, CONTROL, policy, replay_complete

SEED = 20261231
N = 500
TIMES = (35, 33, 38, 40)


def ranked(p, k, n):
    x = p.sort_values(["dt", k, "ts_code"], ascending=[True, False, True])
    return x[x.groupby("dt").cumcount() == n - 1]


def draws(p):
    g = p.groupby("dt", sort=True).size().to_numpy()
    assert p.dt.is_monotonic_increasing and not p.duplicated(KEY).any()
    rng = np.random.default_rng(SEED)
    for i in range(N):
        yield p.iloc[g.cumsum() - g + rng.integers(g)]


def compare(values, real):
    a = np.asarray(values)
    k = int((a >= real).sum())
    return dict(
        ret=real,
        percentile=100 * (a < real).mean(),
        ge=k,
        p=(1 + k) / (1 + len(a)),
        mean=a.mean(),
        **{f"q{i}": np.quantile(a, i / 100) for i in [50, 90, 95, 99]},
    )


def run(out):
    pools = {}

    def prepare(cfg, a, best, b, flags, events, cal, ctx):
        ref = policy(cfg, a, best, b, flags, events, cal, ctx)
        allowed = flags.index[flags.confirm & flags.groups.ge(0.2)]
        for t in TIMES:
            x = pd.read_parquet(out / f"pool{t}.parquet")
            x = (
                x[x.dt.isin(allowed)]
                .sort_values(["dt", "ts_code"])
                .reset_index(drop=True)
            )
            x["decision"] = t
            x["ok"] = x.index.isin(veto(x, events, cal).index) & ~x.trap.fillna(True)
            pools[t] = x
        allrows = pd.concat(
            [ref] + [x.loc[x.ok, KEY + ["decision"]] for x in pools.values()]
        ).drop_duplicates(KEY)
        return allrows

    days, sets, args = assemble(
        CONTROL / "validation", END, {"all": ("frozen", False)}, policy=prepare
    )
    ref = pd.read_parquet(CONTROL / "validation/G75P0T0R2/plan.parquet")
    fixed = ref[ref.decision != 35]
    x = pools[35]
    groups = x.groupby("dt").size()
    common = x[x.dt.isin(groups[groups >= 5].index)]
    print(
        "days/pool/common", len(groups), len(x), groups.ge(5).sum(), groups.describe()
    )
    for t, y in pools.items():
        y.to_csv(out / f"gated{t}.csv", index=False)
    rows = []

    def replay(tag, y, solo=False):
        p = y.loc[y.ok, KEY + ["decision"]]
        full = pd.concat([fixed, p]).drop_duplicates(KEY)
        if tag == "rank1":
            assert set(map(tuple, full.values)) == set(map(tuple, ref.values))
        for name in ["leg2"] if solo else ["leg2", "V6", "strict"]:
            plan = p if name == "leg2" else full
            for case in ["normal", "stress"]:
                info, _, orders = replay_complete(
                    days,
                    settings(args, RULES["V6" if name == "V6" else "strict"]),
                    plan,
                    case == "stress",
                    (),
                )
                if tag == "rank1":
                    target = {
                        "leg2": [0.46128460822320116, 0.3558271174743024],
                        "V6": [1.1878248555494486, 0.5900633396349684],
                        "strict": [0.9533666555494471, 0.5680765396349683],
                    }
                    assert (
                        abs(info["ret"] - target[name][case == "stress"]) < 1e-10
                    ), info
                rows.append(dict(tag=tag, account=name, case=case, days=len(y), **info))
                if not tag.startswith("mc"):
                    orders.to_csv(out / f"{tag}_{name}_{case}.csv", index=False)

    for n in range(1, 6):
        replay("rank" + str(n), ranked(x, "total", n))
        replay("common" + str(n), ranked(common, "total", n))
    replay("no_ridge", ranked(x, "leader", 1))
    for t in TIMES[1:]:
        replay(f"time{t}", ranked(pools[t], "total", 1), True)
    pd.DataFrame(rows).to_csv(out / "controls.csv", index=False)
    print("controls ready", flush=True)
    for i, y in enumerate(draws(x)):
        replay(f"mc{i:03}", y)
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
            pd.DataFrame(rows).to_csv(out / "all.csv", index=False)
    df = pd.DataFrame(rows)
    stats = []
    for (account, case), g in df.groupby(["account", "case"]):
        sims = g.loc[g.tag.str.startswith("mc"), "ret"]
        assert len(sims) == N and sims.notna().all()
        for tag in ["rank1", "no_ridge"]:
            stats.append(
                dict(
                    account=account,
                    case=case,
                    tag=tag,
                    **compare(sims, g.loc[g.tag == tag, "ret"].item()),
                )
            )
    pd.DataFrame(stats).to_csv(out / "stats.csv", index=False)
    print(pd.DataFrame(stats).round(4).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
