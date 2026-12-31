"""V7 per-candidate outcomes. Replay independently, without portfolio competition."""

from pathlib import Path
import sys
import pandas as pd
from dh.free_v3.model import DEV, END, START, KEY, STATE, read, db
from dh.free_hold.account import Bar, Budget, Policy, board_info, replay
from .prior import BASE

STRESS = Policy(delay=1, participation=0.001, slippage=0.003)


def outcome(code, days, market, paths, exit_scores, allocation, policy):
    d = days[0]
    nav, orders = replay(
        days,
        market,
        paths,
        {d: [code]},
        {},
        exit_scores,
        policy,
        "veto",
        False,
        overlay=allocation,
        cache_horizon=len(days),
    )
    buy = orders[0]
    if buy["status"] == "missing_reference":
        return None, None
    if not buy.get("qty"):
        return 0.0, d
    if nav[-1]["positions"]:
        return None, None
    return sum(o.get("pnl", 0.0) for o in orders) / 10000, orders[-1]["day"]


def build(root, stage):
    if stage not in ("dev", "validation"):
        raise ValueError(stage)
    if stage == "dev":
        root.mkdir()
    dest = root / stage
    dest.mkdir()
    end = DEV if stage == "dev" else END
    cal = read("cal", end)
    days = sorted(cal.loc[cal.dt >= START, "dt"])
    windows = {d: days[i : i + 16] for i, d in enumerate(days)}
    src = BASE.parent / "leg1_r3" / stage
    pool = read("Day5_chips/scores", end, root=src)
    history = read("history", end)
    _, roles = board_info(history, cal, None, False)
    mood = read("qq/mood", end)
    lookup = dict(zip(cal.prev, cal.dt))
    alloc = Budget(
        roles, {lookup.get(r.dt): r.breadth for r in mood.itertuples()}, {}, {}
    )
    exit_scores = {(r.ts_code, r.dt): r.p_exit for r in read("qq/exit", end).itertuples()}
    rows = []
    with db() as c:
        c.read_parquet(str(STATE / "bars.parquet")).create_view("bars")
        c.register("history", history)
        for month, g in pool.groupby(pool.dt.str[:6]):
            wanted = pd.DataFrame(
                [(r.ts_code, d) for r in g.itertuples() for d in windows[r.dt]],
                columns=KEY,
            ).drop_duplicates()
            c.register("wanted", wanted)
            market = {
                (k, d): Bar(close, adj, up, down, 0, 0, 0, 0)
                for k, d, close, adj, up, down in c.execute(
                    "select ts_code,dt,close,adj,up_limit,down_limit from history semi join wanted using(ts_code,dt)"
                ).fetchall()
            }
            paths = {}
            for r in (
                c.execute(
                    "select * from bars semi join wanted using(ts_code,dt) where minute_no between 31 and 41"
                )
                .df()
                .itertuples()
            ):
                paths.setdefault((r.ts_code, r.dt), {})[r.minute_no] = r
            for r in g.itertuples():
                args = (r.ts_code, windows[r.dt], market, paths, exit_scores, alloc)
                val, known = outcome(*args, Policy())
                risk, seen = outcome(*args, STRESS)
                rows.append((r.ts_code, r.dt, val, known, risk, seen))
            print(month, len(rows), flush=True)
    frame = pd.DataFrame(rows, columns=KEY + ["net", "known", "stress_net", "seen"])
    frame.to_parquet(dest / "labels.parquet", index=False)
    print(frame[["net", "stress_net"]].describe())


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2])
