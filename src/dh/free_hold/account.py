"""Shared cash replay using the original minute execution engine."""

from dataclasses import dataclass
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from .source import db
from .fit import pool_rows, KEY, START
from .rules import trend_flags, from_snapshot, select
from dh.sim.account import Bar
from dh.sim.minute_fills import Policy, replay


@dataclass
class Budget:
    roles: dict
    breadth: dict
    extra: dict
    targets: dict
    funds: tuple = ()
    trim: bool = True

    def weight(self, code, d, dd):
        if (code, d) in self.extra:
            return 0.20 if self.extra[code, d] == 60 else 0.30
        w = 0.3 if self.breadth[d] >= 0.5 else 0.2
        if dd <= -0.05:
            w *= 0.5
        return min(
            0.35, w * dict(leader=1.25, follower=0.75).get(self.roles.get((code, d)), 1)
        )


def gates(history, idx, calendar):
    flags = trend_flags(idx.sort_values("dt").set_index("dt").close)
    h = history[~history.is_st]
    flags["wide"] = h.pct_chg.gt(0).groupby(h.dt).mean()
    flags["groups"] = (
        h.groupby(["dt", "sector"]).pct_chg.mean().gt(0).groupby(level=0).mean()
    )
    flags["premium"] = h[h.prev_board.eq(True)].groupby("dt").pct_chg.mean()
    flags.index = flags.index.map(dict(zip(calendar.prev, calendar.dt)))
    return flags


def plans(a, m, b, flags, threshold=0.2, gain=0.07, industry=False, original=False, both_windows=False):
    wide = flags.groups if industry else flags.wide
    open_days = flags.index[flags.confirm & wide.ge(threshold)]
    x = a[
        (a.p_seal > a.ref_seal)
        & (a.p_break < a.ref_break)
        & (a.p_premium > 0)
        & (a.p_prior > 0)
    ]
    x = (
        x.sort_values(["dt", "p_prior", "ts_code"], ascending=[True, False, True])
        .groupby("dt")
        .head(5)
    )
    x = x[x.gain.ge(gain - 1e-10)]
    if not original:
        x = x[x.dt.isin(open_days)]
    morning = m[m.dt.isin(open_days)][KEY].assign(decision=35)
    late_days = flags.index[flags.momentum & wide.ge(threshold)]
    late = b[
        b.dt.isin(late_days)
        & b.gain.between(0.02, 0.04)
        & b.abnormal.ge(1.5)
        & b.retreat.ge(-0.01)
        & b.edge.ge(0)
        & b.slope.ge(0.003)
        & b.distance.lt(0.02)
    ].copy()
    if not original:
        late = late[late.dt.isin(open_days)]
    late["score"] = late.p_fill * (late.p_profit - 0.02 * late.p_loss)
    late = late.sort_values(
        ["dt", "score", "ts_code"], ascending=[True, False, True]
    ).drop_duplicates("dt")
    extra = pd.concat([morning, late[KEY + ["decision"]]])
    if not both_windows:
        extra = extra.drop_duplicates("dt")
    return pd.concat([x[KEY].assign(decision=0), extra]).drop_duplicates(KEY)


def board_info(h, cal, pool, noindustry):
    u = h[h.sealed & ~h.is_st].copy()
    if pool is not None:
        u = u.merge(pool.rename(columns={"trade_date": "dt"}), on=KEY)
        u["height"] = u.limit_times
        u["pressure"] = u.fd_amount / u.float_mv
        u["time"] = pd.to_numeric(u.first_time, errors="coerce")
    else:
        u["pressure"] = 0
        u["time"] = 0
    heights = {(r.ts_code, r.dt): r.height for r in u.itertuples()}
    u = u.dropna(subset=["sector"]).sort_values(
        ["height", "time", "pressure", "ts_code"], ascending=[False, True, False, True]
    )
    g = u.groupby(["dt", "sector"])
    u["role"] = np.select(
        [g.ts_code.transform("size").eq(1), g.cumcount().eq(0)],
        ["solo", "leader"],
        default="follower",
    )
    nxt = dict(zip(cal.prev, cal.dt))
    roles = (
        {}
        if noindustry
        else {(r.ts_code, nxt.get(r.dt)): r.role for r in u.itertuples()}
    )
    return heights, roles


def simulate(
    days,
    market,
    paths,
    plan,
    flags,
    heights,
    roles,
    below,
    scores,
    cap=5,
    stress=False,
    omit=(),
    original=False,
    budget_factory=Budget,
    window_rules=None,
    return_ledger=False,
):
    ix = {d: i for i, d in enumerate(days)}
    picks = {}
    extra = {}
    for r in plan.itertuples():
        if r.dt not in ix or (r.dt, r.ts_code) in omit:
            continue
        picks.setdefault(r.dt, []).append(r.ts_code)
        if r.decision:
            extra[r.ts_code, r.dt] = r.decision

    def clock(code, d, age, pos, bar, path, sealed):
        if (code, pos["entry"]) not in extra:
            return None
        prev = days[ix[d] - 1]
        if 3 <= age < cap and sealed and heights.get((code, prev), 0) >= 2:
            return 0
        if age >= 3:
            return 31
        if sealed:
            return 0
        b = market.get((code, prev))
        if b:
            ratio = b.close * b.adj * pos["qty"] / pos["adj"] / pos["cost"]
            if ratio <= 0.97 or ratio >= 1.15:
                return 31
        return 31 if age >= 2 and (code, prev) in below else 0

    policy = (
        Policy(delay=1, participation=0.001, slippage=0.003) if stress else Policy()
    )
    allocation = budget_factory(roles, flags.breadth.to_dict(), extra, {})
    risk = flags.risk.to_dict()
    nav, orders = replay(
        days,
        market,
        paths,
        picks,
        risk,
        scores,
        policy,
        "veto",
        True,
        overlay=allocation,
        entry_times=extra,
        exit_clock=clock,
        cache_horizon=len(days),
        window_rules=window_rules,
    )
    if return_ledger:
        return nav, orders
    v = pd.DataFrame(nav)
    t = pd.DataFrame(orders)
    for col in "entry code qty fee pnl side day status".split():
        if col not in t:
            t[col] = pd.Series(index=t.index, dtype=float)
    leg_by_minute = {0: 1, 60: 3, **dict.fromkeys(range(33, 41), 2)}
    t["leg"] = [
        leg_by_minute[extra.get((r.code, r.entry), 0)] for r in t.itertuples()
    ]
    ev = [
        (k, d)
        for (k, d), n in heights.items()
        if n == 1
        and d in ix
        and ix[d] + 2 < len(days)
        and heights.get((k, days[ix[d] + 1])) == 2
        and heights.get((k, days[ix[d] + 2])) == 3
    ]
    held = {r.day: set(r.held.split(",")) for r in v.itertuples()}
    bought = t.side.eq("buy") & t.qty.gt(0)
    info = dict(
        ret=v.equity.iloc[-1] / 50000 - 1,
        dd=v.dd.min(),
        exposure=(1 - v.cash / v.equity).mean(),
        fees=t.fee.sum(),
        hits=sum(k in held[d] for k, d in ev),
        events=len(ev),
        trades=bought.sum(),
        stale=v.stale.sum(),
        open_end=v.positions.iloc[-1],
        unrealized=v.equity.iloc[-1] - 50000 - t.pnl.sum(),
    )
    for i in [1, 2, 3]:
        leg = t.leg.eq(i)
        info.update(
            {
                f"attempt{i}": (leg & t.side.eq("buy")).sum(),
                f"buy{i}": (leg & bought).sum(),
                f"pnl{i}": t.loc[leg, "pnl"].sum(),
            }
        )
    return info, v, t


def run(out, source, noindustry=False, scope=False, alternative=False):
    folder = out / source
    name = "neutral" if noindustry else source + ("_scope" if scope else "")
    if alternative:
        name += "_learned"
    dest = out / name
    dest.mkdir(exist_ok=True)
    cal = pd.read_parquet(out / "cal.parquet")
    days = cal[cal.dt >= START].dt.tolist()
    assert len(days) == 364
    h = pd.read_parquet(out / "history.parquet")
    assert not h.duplicated(KEY).any()
    flags = gates(h, pd.read_parquet(out / "index.parquet"), cal)
    mood = pd.read_parquet(folder / "mood.parquet").set_index("dt")
    mood.index = mood.index.map(dict(zip(cal.prev, cal.dt)))
    flags = flags.join(mood[["breadth", "risk"]].loc[lambda q: q.index.notna()])
    heights, roles = board_info(
        h, cal, pool_rows() if source == "em" else None, noindustry
    )
    a = pd.read_parquet(folder / "first.parquet")
    z = pd.read_parquet(folder / "exit.parquet")
    scores = {(r.ts_code, r.dt): r.p_exit for r in z.itertuples()}
    m = pd.read_parquet(out / "morning.parquet", filters=[("dt", ">=", START)])
    if noindustry:
        m["sector"] = "market"
    morning = select(from_snapshot(m), "surge")
    del m
    if alternative:
        from .alternative import replacement

        morning = replacement(out)
    b = pd.read_parquet(
        out / ("breakout_neutral" if noindustry else "breakout") / "ten.parquet"
    )
    grid = {
        "normal": {},
        "stress": {},
        "omit5": {},
        "restart2026": {},
        "sector": {"industry": True},
        "scope": {"original": True},
    }
    for threshold in [0.15, 0.2, 0.25, 0.3]:
        grid[f"wide{threshold}"] = dict(threshold=threshold)
    for gain in [0.06, 0.07, 0.08]:
        grid[f"gain{gain}"] = dict(gain=gain)
    for cap in [3, 4, 5, 7]:
        grid[f"cap{cap}"] = {}
    if scope:
        grid.pop("scope")
        for opt in grid.values():
            opt["original"] = True
    if alternative:
        grid = {k: grid[k] for k in ("normal", "stress", "omit5", "restart2026")}
    if noindustry:
        grid = {"normal": {}}
    sets = {k: plans(a, morning, b, flags, **opts) for k, opts in grid.items()}
    sets["normal"].to_csv(dest / "decisions.csv", index=False)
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
    for k, plan in sets.items():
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
            cap=int(k[-1]) if k.startswith("cap") else 5,
            stress=k == "stress",
            omit=omit if k == "omit5" else (),
            original=k == "scope",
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
    result = pd.DataFrame(results)
    result.to_csv(dest / "summary.csv", index=False)
    print(
        result[["case", "ret", "dd", "trades", "hits", "events"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    for source in ["qq", "em"]:
        run(Path(sys.argv[1]), source)
