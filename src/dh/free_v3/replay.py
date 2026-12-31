"""Two phases. Validation can only replay the winners recorded by development."""

from pathlib import Path
import json, sys, hashlib
import pandas as pd
from dh.free_hold.account import simulate, board_info, gates, Bar, db
from dh.free_hold.rules import select
from .model import STATE, KEY, START, DEV, END, read, train
from .policy import CONTROL, grid, decide, SHIELDS

COLS = ["mode", "tight", "split", "shield"]


def assemble(dest, end, configs, *, policy=decide):
    cal = read("cal", end)
    days = cal.loc[cal.dt >= START, "dt"].tolist()
    h = read("history", end)
    flags = gates(h, read("index", end), cal)
    mood = read("qq/mood", end).set_index("dt")
    mood.index = mood.index.map(dict(zip(cal.prev, cal.dt)))
    flags = flags.join(mood.loc[mood.index.notna(), ["breadth", "risk"]])
    heights, roles = board_info(h, cal, None, False)
    ctx = read("context", end, START, root=dest)
    m = read("ranked", end)
    best = select(m.assign(leader=m.total), "surge")
    b = read("feb/ten", end)
    events = pd.read_parquet(STATE / "events.parquet", filters=[("prev", "<", end)])
    base = read("qq/first", end)
    scores = {"original": base, "off": base}
    sets = {}
    for name, cfg in configs.items():
        mode = cfg[0]
        if mode not in scores:
            scores[mode] = read(mode + "/scores", end, root=dest)
        sets[name] = policy(cfg, scores[mode], best, b, flags, events, cal, ctx)
        if tuple(cfg) == ("original", False, True, "none"):
            ref = read("policy_feb_1_1", end)
            pd.testing.assert_frame_equal(
                sets[name].reset_index(drop=True), ref.reset_index(drop=True)
            )
    z = read("qq/exit", end)
    exits = {(r.ts_code, r.dt): r.p_exit for r in z.itertuples()}
    needed = pd.concat(sets.values()).drop_duplicates(KEY)
    windows = pd.DataFrame(
        [
            (r.ts_code, d)
            for r in needed.itertuples()
            for d in days[days.index(r.dt) : days.index(r.dt) + 16]
        ],
        columns=KEY,
    ).drop_duplicates()
    hh = h[h.ts_code.isin(needed.ts_code) & h.dt.ge(START)]
    market = {
        (r.ts_code, r.dt): Bar(r.close, r.adj, r.up_limit, r.down_limit, 0, 0, 0, 0)
        for r in hh.itertuples()
    }
    below = set(zip(hh.ts_code[hh.below], hh.dt[hh.below]))
    paths = {}
    with db() as c:
        c.register("wanted", windows)
        c.read_parquet(
            [str(STATE / (k + ".parquet")) for k in ("bars", "execution66")]
        ).create_view("bars")
        for r in (
            c.execute("select * from bars semi join wanted using(ts_code,dt)")
            .df()
            .itertuples()
        ):
            paths.setdefault((r.ts_code, r.dt), {})[r.minute_no] = r
    return (
        days,
        sets,
        dict(
            market=market,
            paths=paths,
            flags=flags,
            heights=heights,
            roles=roles,
            below=below,
            scores=exits,
        ),
    )


def run(dest, configs, dev):
    days, sets, args = assemble(dest, DEV if dev else END, configs)
    assert days[-1] == (DEV if dev else END)
    if not dev:
        assert len(days) == 364
    rows = []
    for name, p in sets.items():
        omit = set()
        if not dev:
            folder = dest / name
            folder.mkdir()
            p.to_parquet(folder / "plan.parquet", index=False)
        for case in (
            ["normal", "stress"]
            if dev
            else ["normal", "stress", "omit5", "restart2026"]
        ):
            sessions = [d for d in days if d > DEV] if case == "restart2026" else days
            info, v, t = simulate(
                sessions,
                plan=p,
                stress=case == "stress",
                omit=omit if case == "omit5" else (),
                **args,
            )
            if info["stale"] or ("held" in t and t.held.max() >= 15):
                raise ValueError(name)
            if not dev:
                assert not info["open_end"] and abs(info["unrealized"]) < 1e-5
                if case == "normal":
                    omit = set(
                        t[t.side == "sell"]
                        .groupby(["entry", "code"])
                        .pnl.sum()
                        .nlargest(5)
                        .index
                    )
                v.to_csv(folder / (case + "_nav.csv"), index=False)
                t.to_csv(folder / (case + "_orders.csv"), index=False)
            rows.append(
                dict(name=name, case=case, **dict(zip(COLS, configs[name])), **info)
            )
    df = pd.DataFrame(rows)
    df.to_csv(dest / "audit.csv", index=False)
    return df


def choose(df):
    n = df[df.case == "normal"].set_index("name").copy()
    s = df[df.case == "stress"].set_index("name")
    n["stress"] = s.ret
    n["stress_dd"] = s.dd
    n["robust"] = n[["ret", "stress"]].min(axis=1) / n[["dd", "stress_dd"]].abs().max(
        axis=1
    )
    n["filters"] = n.shield.map(lambda k: len(SHIELDS[k]))

    def best(keys):
        return n.sort_values(
            keys + ["filters", "name"], ascending=[False] * len(keys) + [True, True]
        ).index[0]

    return n, {
        "Free_Max": best(["ret", "stress", "dd"]),
        "Free_Balanced": best(["robust", "ret", "stress"]),
    }


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def locked(root):
    record = json.loads((root / "lock.json").read_text())
    table = root / "dev/selection.csv"
    if record["cut"] != DEV or record["selection"] != digest(table):
        raise ValueError("development selection changed")
    normal = pd.read_csv(table)
    stress = normal.assign(ret=normal.stress, dd=normal.stress_dd, case="stress")
    _, winners = choose(pd.concat([normal, stress]))
    candidates = {f"D{i:03}": list(cfg) for i, cfg in enumerate(grid())}
    expected = {key: candidates[value] for key, value in winners.items()}
    if winners != record["ids"] or expected != record["configs"]:
        raise ValueError("winner mismatch")
    return expected


def main(root, phase):
    dev = root / "dev"
    lock = root / "lock.json"
    if phase == "lock":
        if lock.exists():
            raise FileExistsError(lock)
        configs = {f"D{i:03}": cfg for i, cfg in enumerate(grid())}
        table, ids = choose(run(dev, configs, True))
        table.to_csv(dev / "selection.csv")
        record = dict(
            cut=DEV,
            ids=ids,
            configs={k: configs[i] for k, i in ids.items()},
            selection=digest(dev / "selection.csv"),
        )
        with lock.open("x") as f:
            json.dump(record, f, indent=2)
        print(record)
    elif phase == "validate":
        configs = dict(locked(root), Only23=CONTROL)
        dest = root / "validation"
        dest.mkdir()
        train(dest, END, [c[0] for c in configs.values()])
        result = run(dest, configs, False)
        print(result[["name", "case", "ret", "dd", "pnl1", "pnl2", "pnl3"]])
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
