"""Same-date random selections from the common double-confirmation universe."""

import pandas as pd
import numpy as np
from paid_open_study import ROOT, V2, GROUP, DEV, TEST, KEY, bounds, sentiment, Engine
from dragon_accept import distribution


def universe():
    halves = []
    for t in (31, 32):
        x = pd.concat(
            [pd.read_parquet(V2 / s / f"panel{t}.parquet") for s in ["dev", "test"]],
            ignore_index=True,
        )
        halves.append(x[x.dt.ge(DEV) & bounds(x) & sentiment(x)])
    x = halves[1].merge(halves[0][KEY], on=KEY, validate="1:1")
    return x.sort_values(["dt", "ts_code"])


def run():
    dest = ROOT / "test"
    actual = pd.read_csv(dest / "audit.csv", float_precision="round_trip")
    plans = pd.read_csv(dest / "plans.csv", dtype={"dt": str})
    initial = universe()
    book = {day: list(x.itertuples()) for day, x in initial.groupby("dt")}
    e = Engine(initial, True)
    rng = np.random.default_rng(20261231)
    stats = []
    draws = []
    for i in range(500):
        choices = {d: rows[rng.integers(len(rows))] for d, rows in book.items()}
        for arm, group in plans.groupby("arm"):
            assert group.dt.is_unique
            picks = [choices[d] for d in group.dt]
            for start in [TEST, DEV]:
                for stress in [False, True]:
                    nav, _ = e.run(picks, stress, start=start)
                    draws.append(
                        dict(
                            arm=arm,
                            start=start,
                            stress=stress,
                            draw=i,
                            ret=nav[-1]["equity"] / 50000 - 1,
                        )
                    )
    draws = pd.DataFrame(draws)
    draws.to_csv(dest / "placebo-draws.csv", index=False, lineterminator="\n")
    for (arm, start, stress), df in draws.groupby(["arm", "start", "stress"]):
        a = actual[
            (actual.arm == arm)
            & (actual.start == int(start))
            & (actual.stress == stress)
            & (actual.order == "solo")
        ]
        assert len(df) == 500
        stats.append(
            dict(
                arm=arm,
                start=start,
                stress=stress,
                **distribution(df.ret, a.ret.item()),
            )
        )
    pd.DataFrame(stats).to_csv(dest / "placebo.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    run()
