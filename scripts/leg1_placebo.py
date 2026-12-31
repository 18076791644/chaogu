"""Paired first-board placebo, retaining signal dates, cash competition and exits."""

import sys
from pathlib import Path
from collections import namedtuple
import numpy as np
import pandas as pd
from dh.free_v4.allocation import CONTROL, RULES, settings, assemble
from dh.free_v3.model import STATE, END, KEY, read, db
from dh.free_hold.account import simulate

if __package__:
    from .leg2_placebo import compare, N, SEED
else:
    from leg2_placebo import compare, N, SEED

MODES = ("raw", "gain", "matched", "priority")
ROOT = CONTROL / "validation"
TARGET = {
    "leg1": (0.3091442731301943, 0.11856561662049891),
    "V6": (1.1878248555494486, 0.5900633396349684),
    "strict": (0.9533666555494471, 0.5680765396349683),
}
Bar = namedtuple("Minute", "high low close amount vol")


def build(calendar=False):
    ref = read("G75P0T0R2/plan", END, root=ROOT)
    a = read("frozen/scores", END, root=ROOT)
    pre = a[
        (a.p_prior > 0.002)
        & (a.p_premium > 0)
        & (a.p_seal > a.ref_seal)
        & (a.p_break < a.ref_break)
    ].sort_values(["dt", "p_prior", "ts_code"], ascending=[True, False, True])
    first = pre.groupby("dt").head(5)
    chosen = first[first.gain >= 0.075 - 1e-10]
    pd.testing.assert_frame_equal(
        chosen[KEY].reset_index(drop=True),
        ref[ref.decision == 0][KEY].reset_index(drop=True),
    )
    raw = read("Day5_chips/scores", END, root=CONTROL.parent / "leg1_r3/validation")
    if not calendar:
        raw = raw[raw.dt.isin(chosen.dt)]
    raw = raw.sort_values(["dt", "ts_code"]).reset_index(drop=True)
    assert not raw.duplicated(KEY).any()
    # Request the full daily history for every possible ticker. Extra entry windows
    # at 10:00 come from assemble. Load morning paths through the sample end below.
    needed = pd.concat([ref, raw.drop_duplicates("ts_code")[KEY].assign(decision=0)])
    days, _, args = assemble(
        ROOT, END, {"all": ("frozen", False)}, policy=lambda *a: needed
    )
    bounds = (
        pd.concat([ref[KEY], raw[KEY]])
        .groupby("ts_code")
        .dt.min()
        .reset_index(name="begin_dt")
    )
    paths = args["paths"]
    with db() as c:
        c.register("bounds", bounds)
        c.read_parquet(str(STATE / "bars.parquet")).create_view("b")
        cur = c.execute(
            """select ts_code,dt,minute_no,high,low,close,amount,vol from b join bounds using(ts_code)
                        where dt>=begin_dt and minute_no between 31 and 41"""
        )
        while chunk := cur.fetchmany(50000):
            for code, d, t, h, l, px, amount, vol in chunk:
                paths.setdefault((code, d), {})[t] = Bar(h, l, px, amount, vol)

    def sealed(k):
        return round(paths[k][35].close * 100) >= round(args["market"][k].up * 100)

    raw["sealed"] = [sealed(k) for k in zip(raw.ts_code, raw.dt)]
    raw["decision"] = 0
    raw["pass_gain"] = raw.gain >= 0.075 - 1e-10
    raw["priority"] = pd.MultiIndex.from_frame(raw[KEY]).isin(
        pd.MultiIndex.from_frame(pre[KEY])
    )
    picks = chosen[KEY].merge(raw, on=KEY, validate="1:1")
    return days, args, ref, raw, picks


def sampler(raw, picks, mode):
    rng = np.random.default_rng(SEED)
    if mode == "priority":
        pool = raw[raw.priority]
        sizes = pool.groupby("dt").size().clip(upper=5)
        keys = ["dt"]
    else:
        pool = raw if mode == "raw" else raw[raw.pass_gain]
        keys = ["dt", "sealed"] if mode == "matched" else ["dt"]
        sizes = picks.groupby(keys).size()
    slots = picks.groupby(keys).indices
    groups = []
    offset = 0
    for k, idx in pool.groupby(keys).groups.items():
        if isinstance(k, tuple) and len(k) == 1:
            k = k[0]
        if k not in sizes.index:
            continue
        n = int(sizes[k])
        assert len(idx) >= n
        target = np.arange(offset, offset + n) if mode == "priority" else slots[k]
        groups.append((idx.to_numpy(), target))
        offset += n
    assert mode == "priority" or offset == len(picks)
    mask = raw.pass_gain.to_numpy()
    for _ in range(N):
        u = rng.random(len(raw))
        out = np.empty(offset, dtype=int)
        for idx, target in groups:
            out[target] = idx[u[idx].argsort()[: len(target)]]
        yield raw.iloc[out[mask[out]] if mode == "priority" else out]


def summary(nav, ledger, keys):
    last = nav[-1]
    buys = [
        r
        for r in ledger
        if r["side"] == "buy"
        and r.get("qty", 0) > 0
        and (r["code"], r["entry"]) in keys
    ]
    return dict(
        ret=last["equity"] / 50000 - 1,
        dd=min(r["dd"] for r in nav),
        buy1=len(buys),
        stale=sum(r["stale"] for r in nav),
        open_end=last["positions"],
        fees=sum(r.get("fee", 0) for r in ledger),
        pnl1=sum(r.get("pnl", 0) for r in ledger if (r["code"], r["entry"]) in keys),
        unrealized=last["equity"] - 50000 - sum(r.get("pnl", 0) for r in ledger),
    )


def calendar_draws(raw, picks):
    # Permute all daily quotas including zeros, then draw without replacement.
    rng = np.random.default_rng(SEED)
    groups = raw.groupby("dt", sort=True).indices
    quota = picks.groupby("dt").size().reindex(list(groups), fill_value=0).to_numpy()
    assert len(groups) == 364 and min(map(len, groups.values())) >= max(quota)
    for _ in range(N):
        shuffled = rng.permutation(quota)
        idx = np.concatenate(
            [
                rng.choice(g, n, replace=False)
                for g, n in zip(groups.values(), shuffled)
                if n
            ]
        )
        yield raw.iloc[idx]


def run(out, calendar=False):
    days, args, ref, raw, picks = build(calendar)
    modes = ("calendar",) if calendar else MODES
    print(
        "pool",
        len(raw),
        raw.pass_gain.sum(),
        len(picks),
        picks.sealed.sum(),
        picks.dt.nunique(),
        flush=True,
    )
    raw.to_parquet(out / "pool.parquet")
    picks.to_parquet(out / "selected.parquet")
    fixed = ref[ref.decision != 0]
    rows = []
    configs = {
        k: settings(args, RULES["V6" if k == "V6" else "strict"]) for k in TARGET
    }

    def replay(mode, i, x):
        p = x[KEY + ["decision"]]
        full = pd.concat([p, fixed]).drop_duplicates(KEY)
        keys = set(zip(p.ts_code, p.dt))
        assert len(keys) == len(p)
        for account, config in configs.items():
            for stress in [False, True]:
                plan = p if account == "leg1" else full
                nav, ledger = simulate(
                    days, plan=plan, stress=stress, return_ledger=True, **config
                )
                s = summary(nav, ledger, keys)
                if mode == "real":
                    assert abs(s["ret"] - TARGET[account][stress]) < 1e-10, s
                rows.append(
                    dict(
                        mode=mode,
                        draw=i,
                        account=account,
                        case="stress" if stress else "normal",
                        signals=len(p),
                        unsealed=len(p) - x.sealed.sum(),
                        **s,
                    )
                )

    replay("real", -1, picks)
    generators = {
        m: calendar_draws(raw, picks) if calendar else sampler(raw, picks, m)
        for m in modes
    }
    for i in range(N):
        for m, g in generators.items():
            replay(m, i, next(g))
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
            pd.DataFrame(rows).to_csv(
                out / "draws.csv", index=False, lineterminator="\n"
            )
    df = pd.DataFrame(rows)
    stats = []
    for (account, case), g in df.groupby(["account", "case"]):
        real = g[g["mode"] == "real"].iloc[0]
        for m in modes:
            z = g[g["mode"] == m]
            assert len(z) == N and z.ret.notna().all()
            stats.append(
                dict(
                    account=account,
                    case=case,
                    mode=m,
                    actual_buys=real.buy1,
                    avg_buys=z.buy1.mean(),
                    **compare(z.ret, real.ret),
                )
            )
    result = pd.DataFrame(stats)
    result.to_csv(out / "stats.csv", index=False, lineterminator="\n")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--calendar" in sys.argv)
