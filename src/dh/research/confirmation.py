"""Exploratory test: 09:35 confirmation, never buy in the signal bar."""

import numpy as np
import pandas as pd
from dh.data.duck import connect, src
from dh.research.timing import inputs, evaluate, OUT


def confirm(picks):
    with connect(3) as c:
        from dh.research.timing_cache import CACHE

        c.read_parquet(str(CACHE)).create_view("w")
        obs = c.execute(
            f"""select w.ts_code,w.day from w join {src('daily')} d
          on d.ts_code=w.ts_code and d.trade_date=w.day
          where w.win=931 and w.minutes=5 and w.n=5 and w.vwap between w.lo-.005 and w.hi+.005
          and w.last_px>d.pre_close and w.last_px>w.vwap"""
        ).fetchall()
    good = set(obs)
    return {d: [x for x in codes if (x, d) in good] for d, codes in picks.items()}


def study():
    days, picks, markets = inputs()
    filtered = confirm(picks)
    rows = []
    controls = []
    for year in ["2025", "2026"]:
        interval = [d for d in days if d.startswith(year)]
        # Placebo: thin the order list at random, retaining the same signal count.
        # This comparison is descriptive only, since the total uses the whole year.
        rng = np.random.default_rng(int(year))
        pool = [(d, x) for d in interval for x in picks.get(d, [])]
        n = sum(len(filtered.get(d, [])) for d in interval)
        for iteration in range(300):
            random_plan = {}
            for idx in sorted(rng.choice(len(pool), n, replace=False)):
                day, code = pool[idx]
                random_plan.setdefault(day, []).append(code)
            from dh.sim.account import simulate

            nav, _ = simulate(
                interval, markets[936], random_plan, exit_market=markets[931]
            )
            controls.append(
                dict(year=year, trial=iteration, ret=nav[-1]["equity"] / 50000 - 1)
            )
        for hold in [False, True]:
            config = (936, 931, hold)
            for label, plan in [("all", picks), ("confirmed", filtered)]:
                file = f"{year}_{label}_{int(hold)}"
                stats = evaluate(interval, plan, markets, config, save=file)
                rows.append(
                    dict(
                        year=year,
                        group=label,
                        signals=sum(len(plan.get(d, [])) for d in interval),
                        **stats,
                    )
                )
    pd.DataFrame(controls).to_csv(OUT / "placebo.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "confirmation.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    study()
