"""Single evaluation, including the order-level tail and latency audit."""

import pandas as pd
import numpy as np
from dragon_data import ROOT, DEV, TEST, LOCK
from dragon_account import trades, report
from dragon_dev import verify
from dragon_rules import OBS, SEED, setup, pick


def distribution(a, r):
    ge = int((a >= r).sum())
    return dict(
        ret=r,
        mean=a.mean(),
        q50=a.median(),
        q90=a.quantile(0.9),
        q95=a.quantile(0.95),
        q99=a.quantile(0.99),
        ge=ge,
        percentile=100 * (a < r).mean(),
        p=(ge + 1) / (len(a) + 1),
    )


def lottery(pool):
    groups = [list(g.itertuples()) for _, g in pool.groupby("dt")]
    rng = np.random.default_rng(SEED)
    for _ in range(500):
        yield [g[rng.integers(len(g))] for g in groups]


def detail(engine, orders, nav, signals):
    bykey = {(r.ts_code, r.dt): r for r in signals}
    buy = {
        (r["code"], r["entry"]): r
        for r in orders
        if r["side"] == "buy" and r["leg"] == 1
    }
    rows = []
    for tr in trades(nav, orders):
        code, d = tr["code"], tr["entry"]
        signal = bykey[code, d]
        o = buy[code, d]
        n = 0
        for day in engine.days[engine.ix[d] :]:
            if tr["exit"] and day >= tr["exit"]:
                break
            if engine.height.get((code, day), 0) != signal.height + n + 1:
                break
            n += 1
        rows.append(
            dict(
                **tr,
                prior=int(signal.height),
                first_fill=o["detail"][1:5].split(",")[0].strip("("),
                obs_gain=signal.gain,
                fill_gain=tr["fill_px"] / signal.pre_close - 1,
                held_boards=n,
                streak=int(signal.height + n) if n else 0,
                return_on_cost=tr["pnl"] / tr["cost"] if tr["exit"] else None,
            )
        )
    return rows


def run():
    name = verify()
    out = ROOT / "accept"
    out.mkdir()

    def save(rows, k):
        pd.DataFrame(rows).to_csv(out / (k + ".csv"), index=False, lineterminator="\n")

    e, z = setup(True, name == "dragon_ml")
    p, g = pick(z[OBS, 0], name)
    old = pd.read_csv(ROOT / "plans.csv", dtype={"dt": str})
    old = old[(old.name == name) & (old.gate == "sentiment")]
    assert list(zip(old.dt, old.ts_code)) == [
        (r.dt, r.ts_code) for r in p.itertuples() if r.dt <= LOCK
    ]
    p.to_parquet(out / "plan.parquet")
    g.to_parquet(out / "pool.parquet")
    e.fixed.to_parquet(out / "fixed.parquet")
    print("dev reproduced; signals, pool", len(p), len(g), flush=True)
    first = list(p.itertuples())
    audit = []
    alltrades = []
    grid = []
    dist = []
    draws = []
    for start in [TEST, DEV]:
        assert len(e.days[e.ix[start] :]) == (238 if start == TEST else 364)
        for order in ["no1", "solo", "combined"]:
            for legacy in [False] if order == "no1" else [False, True]:
                for stress in [False, True]:
                    nav, o = e.run(
                        [] if order == "no1" else first, stress, order, start, legacy
                    )
                    key = f"{start}_{order}_{int(legacy)}_{int(stress)}"
                    save(nav, key + "_nav")
                    save(o, key + "_orders")
                    attrs = dict(start=start, order=order, legacy=legacy, stress=stress)
                    rows = detail(e, o, nav, first)
                    alltrades.extend([dict(**attrs, **r) for r in rows])
                    audit.append(
                        dict(
                            **attrs,
                            **report(nav, o),
                            hit3=sum(r["streak"] == 3 for r in rows),
                            hit4=sum(r["streak"] >= 4 for r in rows),
                        )
                    )
    save(audit, "audit")
    save(alltrades, "trades")
    save([r for r in alltrades if r["streak"] >= 3], "captures")
    a = pd.DataFrame(audit)
    print(
        a[
            [
                "start",
                "order",
                "legacy",
                "stress",
                "ret",
                "fills",
                "locked",
                "hit3",
                "hit4",
                "open_end",
            ]
        ].to_string(index=False),
        flush=True,
    )
    for (t, j), x in z.items():
        y, _ = pick(x, name)
        for start in [TEST, DEV]:
            for stress in [False, True]:
                nav, o = e.run(list(y.itertuples()), stress, start=start)
                grid.append(
                    dict(
                        start=start,
                        t=t,
                        shift=j * 0.005,
                        stress=stress,
                        **report(nav, o),
                    )
                )
    save(grid, "grid")
    for kind, pool in (
        [("initial", g), ("positive", g[g.pred > 0])]
        if name == "dragon_ml"
        else [("initial", g)]
    ):
        for i, y in enumerate(lottery(pool)):
            assert [r.dt for r in y] == p.dt.tolist()
            for start in [TEST, DEV]:
                for stress in [False, True]:
                    nav, o = e.run(y, stress, start=start)
                    draws.append(
                        dict(
                            pool=kind,
                            draw=i,
                            start=start,
                            stress=stress,
                            **report(nav, o),
                        )
                    )
        print(kind, "finished", flush=True)
    save(draws, "draws")
    for (kind, start, stress), b in pd.DataFrame(draws).groupby(
        ["pool", "start", "stress"]
    ):
        assert len(b) == 500
        actual = a[
            (a.start == start)
            & (a.stress == stress)
            & (~a.legacy)
            & (a.order == "solo")
        ].ret.item()
        dist.append(
            dict(pool=kind, start=start, stress=stress, **distribution(b.ret, actual))
        )
    save(dist, "stats")
    print(pd.DataFrame(dist).round(4).to_string(index=False))


if __name__ == "__main__":
    run()
