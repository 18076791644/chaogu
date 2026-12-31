"""Research-only ledger. Independent entry gate; frozen leg 2/3 orders and exits."""

from collections import namedtuple
import numpy as np
import pandas as pd
from dragon_data import ROOT, DEV, TEST, LOCK, END, conn
from dragon_panel import stages, view
from dragon_sim import replay
from dragon_fill import COST
from dh.free_hold.account import Budget, Bar, board_info, gates
from dh.free_v3.model import read, STATE, KEY
from low_engine import fixed_plan, STRICT

Tick = namedtuple("Tick", "high low close amount vol")


class Account:
    def __init__(self, pool, test=False):
        end = END if test else LOCK
        self.test = test
        cal = read("cal", end)
        h = read("history", end)
        self.heights, self.roles = board_info(h, cal, None, False)
        self.below = set(zip(h.ts_code[h.below], h.dt[h.below]))
        mood = read("qq/mood", end).set_index("dt")
        mood.index = mood.index.map(dict(zip(cal.prev, cal.dt)))
        self.risk = mood.risk.to_dict()
        self.breadth = dict(zip(pool.dt, pool.breadth))
        self.breadth.update(mood.breadth.to_dict())
        self.fixed = (
            fixed_plan(end, gates(h, read("index", end), cal), cal)
            if test
            else pd.DataFrame(columns=KEY + ["minute"])
        )
        self.other = list(self.fixed.itertuples())
        wants = pd.concat([pool[KEY], self.fixed[KEY]]).drop_duplicates()
        self.paths = {}
        self.market = {}
        self.height = {}
        with conn() as c:
            view(c, stages(test))
            self.days = [
                r[0] for r in c.execute("select dt from cal order by dt").fetchall()
            ]
            self.ix = {d: i for i, d in enumerate(self.days)}
            c.register("wants", wants)
            c.execute(
                """create temp table span as with w as (
        select ts_code,dt,i from wants join cal using(dt)),
        ends as (select w.ts_code,w.i,min(d.i) stop_i from w left join d on d.ts_code=w.ts_code and d.i>=w.i and not d.sealed group by 1,2)
        select distinct ts_code,dt from ends join cal c on c.i between ends.i and coalesce(stop_i,100000)+35"""
            )
            q = c.execute(
                """select d.ts_code,d.dt,close,adj,up_limit,down_limit,height from d semi join span using(ts_code,dt)"""
            )
            for code, dt, px, adj, up, down, height in q.fetchall():
                self.market[code, dt] = Bar(px, adj, up, down, 0, 0, 0, 0)
                self.height[code, dt] = height
            q = c.execute("select * from am semi join span using(ts_code,dt)")
            while chunk := q.fetchmany(50000):
                for code, dt, t, hi, lo, px, a, v in chunk:
                    self.paths.setdefault((code, dt), {})[t] = Tick(hi, lo, px, a, v)
            if test:
                c.register("late", self.fixed.loc[self.fixed.minute == 60, KEY])
                c.read_parquet(
                    [str(STATE / (k + ".parquet")) for k in ("bars", "execution66")]
                ).create_view("fixedbars")
                for code, dt, t, hi, lo, px, a, v in c.execute(
                    "select * from fixedbars semi join late using(ts_code,dt) where minute_no>=60"
                ).fetchall():
                    self.paths.setdefault((code, dt), {})[t] = Tick(hi, lo, px, a, v)
        self.cover = set((r.ts_code, r.dt) for r in wants.itertuples())
        assert all(k in self.market for k in self.cover)

    def run(
        self, first, stress=False, order="solo", start=DEV, legacy=False, sessions=None
    ):
        days = self.days[self.ix[start] :] if sessions is None else sessions
        picks = {}
        extra = {}
        times = {}
        signals = {}
        items = [(r, 1) for r in first if r.dt >= start]
        if order != "solo":
            other = [
                (r, 2 if r.minute == 35 else 3) for r in self.other if r.dt >= start
            ]
            items = other + items if order == "second" else items + other
        for r, leg in sorted(items, key=lambda z: z[0].minute):
            k = r.ts_code, r.dt
            if k in times:
                continue
            assert k in self.cover
            picks.setdefault(r.dt, []).append(r.ts_code)
            times[k] = int(r.minute)
            if leg == 1:
                signals[k] = r
            else:
                extra[k] = int(r.minute)

        def clock(code, d, age, pos, bar, path, sealed):
            if (code, pos["entry"]) in signals:
                return 31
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

        budget = Budget(self.roles, self.breadth, extra, {}, trim=False)
        nav, orders = replay(
            days,
            self.market,
            self.paths,
            picks,
            self.risk,
            {},
            COST[stress],
            "sealed",
            True,
            overlay=budget,
            entry_times=times,
            exit_clock=clock,
            independent=signals,
            cache_horizon=len(days),
            window_rules=STRICT,
            sweep_keys=signals,
            legacy=legacy,
        )
        for o in orders:
            k = o["code"], o["entry"]
            o["leg"] = 1 if k in signals else 2 if extra[k] == 35 else 3
        return nav, orders

    def label(self, r):
        i = self.ix[r.dt]
        for n in [25, len(self.days)]:
            nav, o = self.run([r], start=r.dt, sessions=self.days[i : i + n])
            if not o[0].get("qty"):
                return (
                    (None, None)
                    if o[0]["status"] == "missing_reference"
                    else (0.0, r.dt)
                )
            if not nav[-1]["positions"]:
                return (
                    sum(t.get("pnl", 0) for t in o) / (o[0]["amount"] + o[0]["fee"]),
                    o[-1]["day"],
                )
        return None, None


def trades(nav, orders):
    positions = {}
    for r in orders:
        if r["leg"] != 1 or not r.get("qty"):
            continue
        k = r["code"], r["entry"]
        if r["side"] == "buy":
            positions[k] = dict(
                code=k[0],
                entry=k[1],
                cost=r["amount"] + r["fee"],
                pnl=0.0,
                qty=r["qty"],
                exit=None,
                fill_px=r["amount"] / r["qty"],
            )
        else:
            x = positions[k]
            x["pnl"] += r["pnl"]
            x["qty"] -= r["qty"]
            if x["qty"] == 0:
                x["exit"] = r["day"]
    return list(positions.values())


def report(nav, orders):
    rows = trades(nav, orders)
    closed = [r["pnl"] for r in rows if r["exit"]]
    win = [p for p in closed if p > 0]
    loss = [p for p in closed if p < 0]
    b = [r for r in orders if r["leg"] == 1 and r["side"] == "buy"]
    return dict(
        ret=nav[-1]["equity"] / 50000 - 1,
        dd=min(r["dd"] for r in nav),
        signals=len(b),
        fills=len(rows),
        locked=sum(bool(r.get("delay_lock")) for r in b),
        unfilled=sum(r["status"] == "unfilled" for r in b),
        wins=len(win),
        closed=len(closed),
        win_rate=len(win) / len(closed) if closed else None,
        payoff=-np.mean(win) / np.mean(loss) if win and loss else None,
        pnl1=sum(closed),
        stale=sum(v["stale"] for v in nav),
        open_end=nav[-1]["positions"],
    )
