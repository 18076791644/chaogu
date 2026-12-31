"""Strict replay adapter. The leg identity is independent of its observation clock."""

import pandas as pd
from dh.free_v3.model import STATE, START, END, DEV, KEY, read, context, db
from dh.free_hold.account import Budget, Bar, gates, plans, board_info
from dh.free_hold.rules import select
from dh.free_v2.portfolio import veto
from dh.sim.minute_fills import Policy, WindowRules, replay
from low_panel import bars, OUT

STRICT = WindowRules(True, True, 0)
POLICIES = (Policy(), Policy(delay=1, participation=0.001, slippage=0.003))


def fixed_plan(end, flags, cal):
    ranked = read("ranked", end)
    best = select(ranked.assign(leader=ranked.total), "surge")
    ten = read(
        "feb/ten",
        end,
        columns=KEY
        + "decision gain abnormal retreat edge slope distance p_fill p_profit p_loss".split(),
    )
    blank = pd.DataFrame(
        columns=KEY + "p_seal ref_seal p_break ref_break p_premium p_prior gain".split()
    )
    p = plans(blank, best, ten, flags, industry=True, original=True)
    ev = pd.read_parquet(STATE / "events.parquet", filters=[("prev", "<", end)])
    p = veto(p, ev, cal)
    s = read(
        "snap", end, START, columns=KEY + ["n35", "px35", "hi35", "vol35", "cash35"]
    )
    raw = read("raw", end)
    ctx = context(raw, cal, s.merge(raw[KEY + ["pre_close"]], on=KEY))
    p = p.merge(ctx[KEY + ["trap"]], on=KEY, how="left", validate="1:1")
    return p[~p.trap.fillna(True)][KEY + ["decision"]].rename(
        columns={"decision": "minute"}
    )


class Engine:
    def __init__(self, end, pool):
        self.end = end
        cal = read("cal", end)
        h = read("history", end)
        self.days = sorted(cal.dt)
        self.ix = {d: i for i, d in enumerate(self.days)}
        self.heights, self.roles = board_info(h, cal, None, False)
        flags = gates(h, read("index", end), cal)
        mood = read("qq/mood", end).set_index("dt")
        mood.index = mood.index.map(dict(zip(cal.prev, cal.dt)))
        self.risk = mood.risk.fillna(True).to_dict()
        self.breadth = mood.breadth.to_dict()
        self.fixed = fixed_plan(end, flags, cal)
        self.other = list(self.fixed.itertuples(index=False))
        self.scores = {
            (r.ts_code, r.dt): r.p_exit for r in read("qq/exit", end).itertuples()
        }
        starts = (
            pd.concat([pool[KEY], self.fixed[KEY]])
            .groupby("ts_code")
            .dt.min()
            .reset_index(name="start_dt")
        )
        hh = h.merge(starts, on="ts_code")
        hh = hh[hh.dt >= hh.start_dt]
        self.market = {
            (r.ts_code, r.dt): Bar(r.close, r.adj, r.up_limit, r.down_limit, 0, 0, 0, 0)
            for r in hh.itertuples()
        }
        self.below = set(zip(hh.ts_code[hh.below], hh.dt[hh.below]))
        self.paths = {}
        with db() as c:
            bars(c, end)
            c.register("starts", starts)
            c.register(
                "entry_days", pd.concat([pool[KEY], self.fixed[KEY]]).drop_duplicates()
            )
            q = c.execute(
                """select b.* from bars b join starts using(ts_code) left join
             (select ts_code,dt,true needed from entry_days) e using(ts_code,dt)
             where b.dt>=start_dt and (minute_no<=41 or needed)"""
            )
            from collections import namedtuple

            tick = namedtuple("Tick", "high low close amount vol")
            while chunk := q.fetchmany(50000):
                for k, d, t, hi, lo, px, a, v in chunk:
                    self.paths.setdefault((k, d), {})[t] = tick(hi, lo, px, a, v)

    def run(
        self, first, stress=False, order="solo", start=START, omit=(), sessions=None
    ):
        days = self.days[self.ix[start] :] if sessions is None else sessions
        picks, extra, times = {}, {}, {}
        keys = set()
        signals = [
            (r, 1) for r in first if r.dt >= start and (r.ts_code, r.dt) not in omit
        ]
        if order != "solo":
            others = [
                (r, 2 if r.minute == 35 else 3) for r in self.other if r.dt >= start
            ]
            signals = others + signals if order == "second" else signals + others
        # Stable sort by clock, preserving same-minute priority.
        for r, leg in sorted(signals, key=lambda z: z[0].minute):
            k = r.ts_code, r.dt
            if k in times:
                continue
            picks.setdefault(r.dt, []).append(r.ts_code)
            times[k] = int(r.minute)
            if leg == 1:
                keys.add(k)
            else:
                extra[k] = int(r.minute)
        allocation = Budget(self.roles, self.breadth, extra, {})

        def clock(code, d, age, pos, bar, path, sealed):
            if (code, pos["entry"]) not in extra:
                return None
            prev = self.days[self.ix[d] - 1]
            if 3 <= age < 5 and sealed and self.heights.get((code, prev), 0) >= 2:
                return 0
            if age >= 3:
                return 31
            if sealed:
                return 0
            b = self.market.get((code, prev))
            if b:
                ratio = b.close * b.adj * pos["qty"] / pos["adj"] / pos["cost"]
                if ratio <= 0.97 or ratio >= 1.15:
                    return 31
            return 31 if age >= 2 and (code, prev) in self.below else 0

        nav, orders = replay(
            days,
            self.market,
            self.paths,
            picks,
            self.risk,
            self.scores,
            POLICIES[stress],
            "veto",
            True,
            overlay=allocation,
            entry_times=times,
            exit_clock=clock,
            cache_horizon=len(days),
            window_rules=STRICT,
        )
        for r in orders:
            r["leg"] = (
                1
                if (r["code"], r["entry"]) in keys
                else (2 if extra[r["code"], r["entry"]] == 35 else 3)
            )
        buys = [r for r in orders if r["leg"] == 1 and r["side"] == "buy"]
        total = nav[-1]["equity"] / 50000 - 1
        dd = min(r["dd"] for r in nav)
        result = dict(
            ret=total,
            dd=dd,
            ratio=total / abs(dd) if dd else 0,
            signals=sum(r.dt >= start for r in first),
            attempts=len(buys),
            sealed=sum(r["status"] == "sealed_935" for r in buys),
            fills=sum(r.get("qty", 0) > 0 for r in buys),
            risk=sum(r["status"] == "risk" for r in buys),
            pnl1=sum(r.get("pnl", 0) for r in orders if r["leg"] == 1),
            stale=sum(r["stale"] for r in nav),
            open_end=nav[-1]["positions"],
        )
        return result, orders, nav

    def label(self, r):
        i = self.ix[r.dt]
        for n in [16, len(self.days)]:
            s, o, _ = self.run([r], start=r.dt, sessions=self.days[i : i + n])
            if not s["open_end"]:
                if o[0]["status"] in ["risk", "missing_reference"]:
                    return None, None
                return s["pnl1"] / 50000, o[-1]["day"]
        return None, None
