"""Single post-lock evaluation; no model selection occurs here."""

import sys, json
from pathlib import Path
import pandas as pd
import numpy as np
from low_book import (
    OUT,
    DEV,
    END,
    START,
    TIMES,
    BANDS,
    SEED,
    compare,
    verify,
    setup,
    choose_pool,
)
from low_engine import Engine


def omit_keys(orders, n):
    pnl = {}
    for x in orders:
        if x["leg"] == 1 and x["side"] == "sell":
            k = (x["code"], x["entry"])
            pnl[k] = pnl.get(k, 0) + x["pnl"]
    return set(sorted([k for k in pnl if pnl[k] > 0], key=lambda k: (-pnl[k], k))[:n])


def random_plans(g):
    blocks = [list(a.itertuples()) for _, a in g.groupby("dt")]
    rng = np.random.default_rng(SEED)
    for i in range(500):
        yield [a[rng.integers(len(a))] for a in blocks]


def verdict(df, grid, stats, eligible):
    def get(period, order, stress, omit=0):
        return df[
            (df.period == period)
            & (df.order == order)
            & (df.stress == stress)
            & (df.omit == omit)
        ].iloc[0]

    A = True
    for period in ("full", "restart"):
        for stress in [False, True]:
            base = get(period, "no1", stress)
            A &= get(period, "solo", stress).ret > 0
            for order in ("first", "second"):
                r = get(period, order, stress)
                A &= r.ratio >= base.ratio and (not stress or r.ret >= base.ret)
    B = True
    for stress in [False, True]:
        s = get("full", "solo", stress)
        B &= (
            s.fills >= 20
            and s.sealed <= 0.05 * s.signals
            and get("restart", "solo", stress).ret > 0
        )
        B &= all(get("full", "solo", stress, n).ret > 0 for n in (3, 5))
    pivot = grid.pivot(index=["t", "lo"], columns="stress", values="ret")
    C = (
        (pivot.min(axis=1) > 0).sum() >= 7
        and pivot[True].median() > 0
        and pivot[True].median() >= get("full", "solo", True).ret / 2
    )
    D = stats.p.max() <= 0.05
    return {k: bool(v) for k, v in dict(eligible=eligible, A=A, B=B, C=C, D=D).items()}


def run():
    lock = verify()
    name = lock["winner"]
    root = OUT / "accept"
    root.mkdir()
    z, e, m = setup(True, [name])
    plan, g = choose_pool(z, m, name)
    old = pd.read_csv(OUT / "dev/score.csv", dtype={"dt": str})
    old = old[(old.name == name) & (old.minute.isin([35, 45]))]
    assert list(zip(old.dt, old.ts_code, old.minute)) == [
        (r.dt, r.ts_code, r.minute) for r in plan.itertuples() if r.dt <= DEV
    ]
    assert len(e.days[e.ix[START] :]) == 364
    plan.to_parquet(root / "plan.parquet")
    g.to_parquet(root / "pool.parquet")
    e.fixed.to_parquet(root / "fixed.parquet")
    first = list(plan.itertuples())

    def save(rows, name):
        pd.DataFrame(rows).to_csv(
            root / (name + ".csv"), index=False, lineterminator="\n"
        )

    results = []
    for period, start in [
        ("full", START),
        ("restart", next(d for d in e.days if d > DEV)),
    ]:
        for stress in (False, True):
            for order in ["no1", "solo", "first", "second"]:
                chosen = [] if order == "no1" else first
                s, o, v = e.run(chosen, stress, order, start)
                key = f"{period}_{order}_{int(stress)}"
                save(o, key + "_orders")
                save(v, key + "_nav")
                results.append(
                    dict(
                        period=period,
                        order=order,
                        stress=stress,
                        omit=0,
                        removed=0,
                        **s,
                    )
                )
                if order != "no1":
                    for n in [3, 5]:
                        skip = omit_keys(o, n)
                        info, _, _ = e.run(chosen, stress, order, start, skip)
                        results.append(
                            dict(
                                period=period,
                                order=order,
                                stress=stress,
                                omit=n,
                                removed=len(skip),
                                **info,
                            )
                        )
    save(results, "audit")
    df = pd.DataFrame(results)
    print(
        df[df.omit == 0][
            [
                "period",
                "order",
                "stress",
                "ret",
                "dd",
                "signals",
                "fills",
                "sealed",
                "open_end",
            ]
        ].to_string(index=False),
        flush=True,
    )
    grid = []
    for t in TIMES:
        for j, (lo, hi) in enumerate(BANDS):
            p, _ = choose_pool(z, m, name, t, j)
            for stress in (False, True):
                s, _, _ = e.run(list(p.itertuples()), stress)
                grid.append(dict(t=t, lo=lo, hi=hi, stress=stress, **s))
    save(grid, "grid")
    draws = []
    for i, random in enumerate(random_plans(g)):
        assert [r.dt for r in random] == plan.dt.tolist()
        for stress in (False, True):
            s, _, _ = e.run(random, stress)
            draws.append(dict(draw=i, stress=stress, **s))
    save(draws, "draws")
    stats = []
    for stress in (False, True):
        actual = df[
            (df.period == "full")
            & (df.order == "solo")
            & (df.omit == 0)
            & (df.stress == stress)
        ].ret.item()
        stats.append(
            dict(
                stress=stress,
                **compare([x["ret"] for x in draws if x["stress"] == stress], actual),
            )
        )
    save(stats, "stats")
    print(stats)
    result = verdict(df, pd.DataFrame(grid), pd.DataFrame(stats), lock["eligible"])
    (root / "verdict.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    run()
