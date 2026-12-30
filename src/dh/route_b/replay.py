"""Replay all variants with shared market bars but independent accounts."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from dh.free_hold.account import gates, board_info, KEY, START, simulate, db, Bar
from .model import choose


def run(root):
    out = root / "base"
    folder = out / "qq"
    cal = pd.read_parquet(out / "cal.parquet")
    days = cal[cal.dt >= START].dt.tolist()
    assert len(days) == 364
    h = pd.read_parquet(out / "history.parquet")
    flags = gates(h, pd.read_parquet(out / "index.parquet"), cal)
    mood = pd.read_parquet(folder / "mood.parquet").set_index("dt")
    mood.index = mood.index.map(dict(zip(cal.prev, cal.dt)))
    flags = flags.join(mood[["breadth", "risk"]].loc[lambda q: q.index.notna()])
    heights, roles = board_info(h, cal, None, False)
    z = pd.read_parquet(folder / "exit.parquet")
    scores = {(r.ts_code, r.dt): r.p_exit for r in z.itertuples()}
    old = pd.read_parquet(folder / "first.parquet")
    first = pd.read_parquet(root / "first/signals.parquet")
    m = pd.read_parquet(root / "ranked.parquet")
    b = pd.read_parquet(out / "breakout/ten.parquet")
    events = pd.read_parquet(root / "events.parquet")
    sets = {}
    for step in range(5):
        for scope in (False, True):
            for timing in ["after", "before"] if step >= 3 else ["after"]:
                name = "qq_scope" if scope else "qq"
                sets[name, step, timing] = choose(
                    first if step else old,
                    m,
                    b,
                    flags,
                    events,
                    step,
                    scope,
                    timing == "before",
                )

    needed = pd.concat(list(sets.values())).drop_duplicates(KEY)
    windows = pd.DataFrame(
        [
            (r.ts_code, d)
            for r in needed.itertuples()
            for d in days[days.index(r.dt) : days.index(r.dt) + 16]
        ],
        columns=KEY,
    ).drop_duplicates()
    codes = set(needed.ts_code)
    hh = h[h.ts_code.isin(codes) & h.dt.ge(START)]
    market = {
        (r.ts_code, r.dt): Bar(r.close, r.adj, r.up_limit, r.down_limit, 0, 0, 0, 0)
        for r in hh.itertuples()
    }
    below = set(zip(hh.ts_code[hh.below], hh.dt[hh.below]))
    paths = {}
    with db() as c:
        c.register("wanted", windows)
        c.read_parquet(
            [str(out / "bars.parquet"), str(out / "execution66.parquet")]
        ).create_view("bars")
        for r in (
            c.execute("select * from bars semi join wanted using(ts_code,dt)")
            .df()
            .itertuples()
        ):
            paths.setdefault((r.ts_code, r.dt), {})[r.minute_no] = r
    results = []
    for (name, step, timing), plan in sets.items():
        dest = root / f"{name}_{step}_{timing}"
        dest.mkdir(exist_ok=True)
        plan.to_csv(dest / "decisions.csv", index=False)
        for k in ("normal", "stress", "omit5", "restart2026"):
            info, v, t = simulate(
                days if k != "restart2026" else [d for d in days if d >= "20260101"],
                market,
                paths,
                plan,
                flags,
                heights,
                roles,
                below,
                scores,
                cap=5,
                stress=k == "stress",
                omit=omit if k == "omit5" else (),
                original=name == "qq_scope",
            )
            if k == "normal":
                omit = set(
                    t[t.side == "sell"]
                    .groupby(["entry", "code"])
                    .pnl.sum()
                    .astype(float)
                    .nlargest(5)
                    .index
                )
            if "held" in t and t.held.max() >= 15:
                raise ValueError("extend path")
            results.append(dict(source=name, step=step, timing=timing, case=k, **info))
            v.to_csv(dest / f"{k}_nav.csv", index=False)
            t.to_csv(dest / f"{k}_orders.csv", index=False)
    result = pd.DataFrame(results)
    for name in ("qq", "qq_scope"):
        expected = (
            pd.read_csv(out / name / "summary.csv")
            .set_index("case")
            .drop(columns="source")
        )
        actual = result[(result.source == name) & result.step.eq(0)].set_index("case")[
            expected.columns
        ]
        np.testing.assert_allclose(
            actual, expected.loc[actual.index], atol=1e-8, rtol=1e-10
        )
    result.to_csv(root / "results.csv", index=False)
    print(result[result.case == "normal"].round(4).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
