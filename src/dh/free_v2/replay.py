from pathlib import Path
import sys, pandas as pd
from dh.free_hold.account import gates, board_info, START, KEY, Bar, db, simulate


def run(out):
    folder = out / "qq"
    cal = pd.read_parquet(out / "cal.parquet")
    days = cal[cal.dt >= START].dt.tolist()
    assert len(days) == 364
    h = pd.read_parquet(out / "history.parquet")
    assert not h.duplicated(KEY).any()
    flags = gates(h, pd.read_parquet(out / "index.parquet"), cal)
    mood = pd.read_parquet(folder / "mood.parquet").set_index("dt")
    mood.index = mood.index.map(dict(zip(cal.prev, cal.dt)))
    flags = flags.join(mood[["breadth", "risk"]].loc[lambda q: q.index.notna()])
    heights, roles = board_info(h, cal, None, False)

    z = pd.read_parquet(folder / "exit.parquet")
    scores = {(r.ts_code, r.dt): r.p_exit for r in z.itertuples()}

    sets = {p.stem: pd.read_parquet(p) for p in sorted(out.glob("policy_*.parquet"))}
    assert len(sets) == 8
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

    for name, plan in sets.items():
        dest = out / name
        dest.mkdir(exist_ok=True)
        for k in ["normal", "stress", "omit5", "restart2026"]:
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
            results.append(dict(source=name, case=k, **info))
            v.to_csv(dest / f"{k}_nav.csv", index=False)
            t.to_csv(dest / f"{k}_orders.csv", index=False)
    df = pd.DataFrame(results)
    df.to_csv(out / "audit.csv", index=False)
    print(df[df.case == "normal"][["source", "ret", "dd", "trades"]])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
