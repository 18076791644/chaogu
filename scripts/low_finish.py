"""Resume saved baseline ledgers. Count only executed sales when omitting winners."""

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


from low_accept import random_plans, verdict, omit_keys as original_omit


def omit_keys(orders, n):
    return original_omit([r for r in orders if r.get("qty", 0) > 0 and "pnl" in r], n)


def restore(root, key, chosen):
    v = pd.read_csv(root / (key + "_nav.csv"), float_precision="round_trip")
    o = pd.read_csv(
        root / (key + "_orders.csv"),
        dtype={"day": str, "entry": str},
        float_precision="round_trip",
    )
    assert len(v) == 364
    b = o[(o.leg == 1) & (o.side == "buy")]
    ret = v.equity.iloc[-1] / 50000 - 1
    info = dict(
        ret=ret,
        dd=v.dd.min(),
        ratio=ret / abs(v.dd.min()) if v.dd.min() else 0,
        signals=len(chosen),
        attempts=len(b),
        sealed=b.status.eq("sealed_935").sum(),
        fills=b.qty.gt(0).sum(),
        risk=b.status.eq("risk").sum(),
        pnl1=o.loc[o.leg == 1, "pnl"].sum(),
        stale=v.stale.sum(),
        open_end=v.positions.iloc[-1],
    )
    return info, o[o.qty.gt(0)].to_dict("records")


def run():
    lock = verify()
    name = lock["winner"]
    original = OUT / "accept"
    root = OUT / "finish"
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
                key = f"{period}_{order}_{int(stress)}"
                if (original / (key + "_nav.csv")).exists():
                    s, o = restore(original, key, chosen)
                else:
                    s, o, v = e.run(chosen, stress, order, start)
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
