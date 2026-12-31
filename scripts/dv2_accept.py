"""Single locked replay. Results are diagnostics, never an input to selection."""

import numpy as np
import pandas as pd
from dragon_accept import detail, distribution
from dragon_account import report
from dragon_data import DEV, TEST, LOCK
from dv2_fit import ROOT, SEED, pick, setup
from dv2_run import verify


def random_plans(pool, plan):
    rng = np.random.default_rng(SEED)
    counts = plan.groupby("dt").size().to_dict()
    choices = [
        (list(g.sort_values("ts_code").itertuples()), counts[d])
        for d, g in pool.groupby("dt")
    ]
    assert len(choices) == len(counts)
    for _ in range(500):
        yield [
            rows[i]
            for rows, n in choices
            for i in rng.choice(len(rows), size=n, replace=False)
        ]


def evaluate():
    name = verify()
    out = ROOT / "accept"
    out.mkdir()

    def save(x, k):
        pd.DataFrame(x).to_csv(out / (k + ".csv"), index=False, lineterminator="\n")

    e, z = setup(True, name)
    p, g, h = pick(z, name)
    old = pd.read_parquet(ROOT / "dev" / f"{name}.parquet")
    pd.testing.assert_frame_equal(
        p[p.dt <= LOCK][["ts_code", "dt", "pred"]].reset_index(drop=True),
        old[["ts_code", "dt", "pred"]].reset_index(drop=True),
        check_exact=False,
        atol=1e-10,
        rtol=1e-10,
    )
    for k, x in [("plan", p), ("initial", g), ("positive", h), ("fixed", e.fixed)]:
        x.to_parquet(out / (k + ".parquet"), index=False)
    first = list(p.itertuples())
    audit = []
    trades = []
    grid = []
    draws = []
    actual = {}
    for start in [TEST, DEV]:
        assert len(e.days[e.ix[start] :]) == (238 if start == TEST else 364)
        for order in ["no1", "solo", "combined"]:
            for stress in (False, True):
                a = dict(start=start, order=order, stress=stress)
                nav, o = e.run(
                    [] if order == "no1" else first, stress, order=order, start=start
                )
                key = f"{start}_{order}_{int(stress)}"
                save(nav, key + "_nav")
                save(o, key + "_orders")
                rows = detail(e, o, nav, first)
                trades.extend([dict(**a, **t) for t in rows])
                stats = report(nav, o)
                if order == "solo":
                    actual[start, stress] = stats["ret"]
                audit.append(
                    dict(
                        **a,
                        **stats,
                        high=sum(t["fill_gain"] >= 0.095 - 1e-10 for t in rows),
                        three=sum(t["streak"] == 3 for t in rows),
                        four=sum(t["streak"] == 4 for t in rows),
                        five_plus=sum(t["streak"] >= 5 for t in rows),
                    )
                )
    save(audit, "audit")
    save(trades, "trades")
    save([t for t in trades if t["streak"] >= 3], "captures")
    print(
        pd.DataFrame(audit)[
            [
                "start",
                "order",
                "stress",
                "ret",
                "dd",
                "fills",
                "high",
                "three",
                "four",
                "five_plus",
            ]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    for w in [-0.005, 0, 0.005]:
        for cut in [-0.0025, 0, 0.0025]:
            items = list(pick(z, name, w, cut)[0].itertuples())
            for start in [TEST, DEV]:
                for stress in [False, True]:
                    if w == cut == 0:
                        stats = next(
                            {
                                k: v
                                for k, v in r.items()
                                if k not in ("start", "stress", "order")
                            }
                            for r in audit
                            if r["start"] == start
                            and r["stress"] == stress
                            and r["order"] == "solo"
                        )
                    else:
                        stats = report(*e.run(items, stress, start=start))
                    grid.append(
                        dict(width=w, cut=cut, start=start, stress=stress, **stats)
                    )
    save(grid, "grid")
    for kind, pool in [("initial", g), ("positive", h)]:
        for i, items in enumerate(random_plans(pool, p)):
            for start in [TEST, DEV]:
                for stress in [False, True]:
                    ret = e.run(items, stress, start=start)[0][-1]["equity"] / 50000 - 1
                    draws.append(
                        dict(pool=kind, draw=i, start=start, stress=stress, ret=ret)
                    )
    save(draws, "draws")
    dist = []
    for (kind, start, stress), x in pd.DataFrame(draws).groupby(
        ["pool", "start", "stress"]
    ):
        assert len(x) == 500
        dist.append(
            dict(
                pool=kind,
                start=start,
                stress=stress,
                **distribution(x.ret, actual[start, stress]),
            )
        )
    save(dist, "stats")
    print(pd.DataFrame(dist).round(5).to_string(index=False))


if __name__ == "__main__":
    evaluate()
