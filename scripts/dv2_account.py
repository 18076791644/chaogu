"""Frozen V1 entry ordering and exits, split the first pick's budget for top two."""

from dragon_account import Account, Tick, Budget, replay, COST, STRICT, DEV


class SplitBudget(Budget):
    def weight(self, code, d, dd):
        if (code, d) in self.extra or d not in self.pairs:
            return super().weight(code, d, dd)
        return super().weight(self.pairs[d], d, dd) / 2


class Engine(Account):
    def __init__(self, pool, test=False):
        super().__init__(pool, test)
        for r in pool.itertuples():
            # Reference only, never tradable. The first eligible bar is 09:31.
            self.paths.setdefault((r.ts_code, r.dt), {})[30] = Tick(
                None, None, r.open, None, None
            )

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

        budget = SplitBudget(self.roles, self.breadth, extra, {}, trim=False)
        budget.pairs = {}
        for (code, d), signal in signals.items():
            if getattr(signal, "split", False):
                budget.pairs.setdefault(d, code)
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
