"""Frozen-account paired experiments with independent sentiment-driven sleeves."""

from dataclasses import dataclass, replace
from pathlib import Path
import pandas as pd
import numpy as np
from dh.research import active_rotation as v8, breakout_v11 as v11, integrated
from dh.data.duck import connect, src
from dh.sim.minute_fills import Policy
from .signals import TRACKS, recovery, impulse, shortlist, KEY, ROOT


@dataclass
class Budget(v11.Sized):
    pulse: frozenset = frozenset()
    fraction: float = 0.1

    def weight(self, code, d, dd):
        if (code, d) in self.pulse:
            return self.fraction * (0.25 if dd <= -0.11 else 0.5 if dd <= -0.07 else 1)
        return super().weight(code, d, dd)


def events(days):
    with connect(4) as c:
        u = c.execute(
            f"""select trade_date,ts_code,limit_times n from {src('limit_list_d')}
        where "limit"='U' and (ts_code like '60%.SH' or ts_code like '00%.SZ') and trade_date between ? and ?""",
            [days[0], days[-1]],
        ).df()
    boards = {(r.ts_code, r.trade_date): r.n for r in u.itertuples()}
    ix = {d: i for i, d in enumerate(days)}
    starts = {
        (k, d)
        for (k, d), n in boards.items()
        if n == 1
        and ix[d] + 2 < len(days)
        and boards.get((k, days[ix[d] + 1])) == 2
        and boards.get((k, days[ix[d] + 2])) == 3
    }
    return boards, starts


def capture(orders, starts):
    filled = orders[orders.qty.gt(0)]
    bought = filled[filled.side.eq("buy")]
    ends = (
        filled[filled.side.eq("sell") & filled.status.eq("sell")]
        .set_index(["code", "entry"])
        .day.to_dict()
    )
    return {
        (code, d)
        for code, entry in zip(bought.code, bought.entry)
        for d in starts.get(code, [])
        if entry <= d < ends.get((code, entry), "99999999")
    }


def inputs(dest):
    env, base, b, _ = v8.pf.prepare()
    days = env[0]
    boards, events3 = events(days)
    original = pd.read_csv(
        integrated.OUT / "breadth20_plan.csv", dtype={"dt": str}
    ).assign(pulse=False)
    ranks = {
        t: pd.read_parquet(dest / f"rank{t}.parquet") for t in ("35", "40", "no_l2")
    }
    rows = ranks["35"]
    picks = {t: shortlist(rows, t) for t in TRACKS}
    picks.update(
        {
            name: shortlist(rows, style=name)
            for name in ["balanced", "early", "reversal", "pursuit", "execution"]
        }
    )
    picks["later"] = shortlist(ranks["40"])
    picks["no_l2"] = shortlist(ranks["no_l2"])
    picks["pair"] = shortlist(rows, limit=2)
    picks["both"] = pd.concat([picks["balanced"], picks["later"]]).drop_duplicates(KEY)
    picks["strict"] = shortlist(rows[rows.quality])
    for name, th in [("impulse", 0.01), ("soft", 0.005), ("hard", 0.015), ("plain", 0)]:
        picks[name] = impulse(rows, th, name == "plain").drop_duplicates("dt")
    picks["impulse40"] = impulse(ranks["40"]).drop_duplicates("dt")
    picks["fast"] = picks["impulse"]
    for name, shock in [("recovery", -2.0), ("shallow", -1.5), ("deep", -2.5)]:
        picks[name] = recovery(rows, shock)
    picks["recovery_no_l2"] = recovery(rows, use_l2=False)
    picks["recovery40"] = recovery(ranks["40"])
    plans = {"baseline": original}
    for name, p in picks.items():
        plus = (
            p[KEY + ["minute"]]
            .rename(columns={"minute": "decision"})
            .assign(pulse=True)
        )
        plans[name] = (
            pd.concat([original, plus])
            .sort_values(["dt", "decision"], kind="stable")
            .drop_duplicates(KEY)
        )
        if name in TRACKS:
            plans[name + "_only"] = plus
    # Reuse historical base paths; load only relevant windows for new symbols.
    v11.extend(env, [original])
    more = pd.concat(list(plans.values())).drop_duplicates(KEY)
    more = more[more.pulse]
    v8.early_flow.extend(env, [more])
    with connect(4) as c:
        c.register("new_entries", more)
        c.read_parquet(str(v11.timed.RAW)).create_view("mm")
        bars = c.execute(
            "select m.* from mm m semi join new_entries using(ts_code,dt) where minute_no between 42 and 50"
        ).df()
    for r in bars.itertuples():
        env[2].setdefault((r.ts_code, r.dt), {})[r.minute_no] = r
    allocation = Budget(
        b.roles,
        b.breadth,
        {},
        True,
        True,
        True,
        budget=0.30,
        portion=0.20,
        moving=v8.stops(),
    )
    return env, base, allocation, boards, events3, plans, more


def compare(dest):
    run_suite(dest, *inputs(dest))


def run_suite(dest, env, base, allocation, boards, events3, plans, more=None):
    days = env[0]
    ix = {d: i for i, d in enumerate(days)}
    starts = {}
    for code, d in events3:
        starts.setdefault(code, []).append(d)
    result = []
    extended = more is None

    def test(name, cap=5, weight=0.1, mode="normal", delay=0, omit=(), label=None):
        nonlocal extended
        solo = name.endswith("_only")
        core = {} if solo else base
        plan = plans[name]
        times = {
            (r.ts_code, r.dt): r.decision
            for r in plan.itertuples()
            if r.ts_code not in core.get(r.dt, [])
        }
        pulse = frozenset(
            (r.ts_code, r.dt)
            for r in plan.itertuples()
            if r.pulse and (r.ts_code, r.dt) in times
        )
        opt = replace(
            allocation,
            late=frozenset(k for k, t in times.items() if t == 60),
            pulse=pulse,
            fraction=weight,
        )

        def hold(code, d, age, pos, bar, path, sealed):
            if name == "fast" and (code, pos["entry"]) in pulse and not sealed:
                return 31
            if (
                (code, pos["entry"]) in times
                and 3 <= age < cap
                and sealed
                and boards.get((code, days[ix[d] - 1]), 0) >= 2
            ):
                return 0

        policy = (
            Policy()
            if not delay
            else Policy(delay=delay, participation=0.001, slippage=0.003)
        )
        data = []
        while True:
            try:
                stats, pnl = v8.simulate(
                    env,
                    core,
                    opt,
                    plan,
                    policy=policy,
                    max_age=3,
                    entry_times=times,
                    exit_override=hold,
                    independent=pulse,
                    ledger=lambda nav, t: data.extend([nav, t]),
                    omit=set(omit),
                    cache_horizon=len(days) if extended else 45,
                )
                break
            except ValueError as exc:
                if more is None or extended or "extend minute cache" not in str(exc):
                    raise
                windows = [
                    (code, days[j])
                    for code, d in more.groupby("ts_code").dt.min().items()
                    for j in range(ix[d] + 45, len(days), 45)
                ]
                v8.early_flow.extend(
                    env, [pd.DataFrame(windows, columns=["ts_code", "dt"])]
                )
                extended = True
        nav, t = data
        hits = capture(t, starts)
        t["pulse"] = [(r.code, r.entry) in pulse for r in t.itertuples()]
        trades = t[t.side.eq("buy") & t.qty.gt(0)]
        key = label or name
        result.append(
            dict(
                strategy=key,
                condition=mode,
                **stats,
                captured=len(hits),
                universe=len(events3),
                capture_rate=len(hits) / len(events3),
                pulse_buys=int(trades.pulse.sum()),
                pulse_pnl=t.loc[t.pulse, "pnl"].sum(),
                sealed=sum(
                    boards.get((r.code, r.entry), 0) > 0 for r in trades.itertuples()
                ),
            )
        )
        if mode in ("normal", "stress"):
            t.to_csv(dest / f"{key}_{mode}_orders.csv", index=False)
            nav.to_csv(dest / f"{key}_{mode}_nav.csv", index=False)
        return pnl

    for name in plans:
        for delay in (0, 1):
            mode = "normal" if not delay else "stress"
            test(name, cap=3 if name == "baseline" else 5, mode=mode, delay=delay)
            if name == "baseline":
                test(name, mode=mode, delay=delay, label="hold")
    for name in (
        "baseline",
        "balanced",
        "reversal",
        "early",
        "impulse",
        "fast",
        "recovery",
    ):
        if name not in plans:
            continue
        for cap in (3, 4, 5, 7):
            pnl = test(name, cap=cap, mode=f"cap{cap}")
            if cap == 5:
                test(name, mode="omit5", omit=pnl.nlargest(5).index)
        for w in (0.05, 0.15):
            test(name, weight=w, mode=f"weight{int(w*100)}")
        test(name, mode="delay2", delay=2)
    reference = pd.read_csv(dest / "baseline_normal_nav.csv").equity
    rng = np.random.default_rng(2026)
    # Paired block bootstrap of daily excess log returns, conditional on observed paths.
    idx = (
        rng.integers(0, len(days), size=(1000, (len(days) + 9) // 10, 1))
        + np.arange(10)
    ) % len(days)
    idx = idx.reshape(len(idx), -1)[:, : len(days)]
    for record in result:
        if record["condition"] != "normal":
            continue
        equity = pd.read_csv(dest / (record["strategy"] + "_normal_nav.csv")).equity
        excess = np.diff(np.log(np.r_[50000, equity])) - np.diff(
            np.log(np.r_[50000, reference])
        )
        draws = np.expm1(excess[idx].sum(axis=1))
        record["relative_p05"], record["relative_p95"] = np.quantile(
            draws, [0.05, 0.95]
        )
    df = pd.DataFrame(result)
    df.to_csv(dest / "summary.csv", index=False)
    print(
        df[df.condition.eq("normal")][
            [
                "strategy",
                "ret",
                "dd",
                "exposure",
                "h3",
                "capture_rate",
                "captured",
                "pulse_buys",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
