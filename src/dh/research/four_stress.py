"""Sensitivity checks for the shortlist. No post-entry data in the watch list."""

import pandas as pd
from dh.research.four_models import OUT, START, selections, inputs, simulate
from dh.sim.account import price


class Restricted:
    # Override price feasibility only, never close or adjustment marks on held days.
    def __init__(self, book, mode):
        self.book, self.mode = book, mode

    def get(self, key):
        from dataclasses import replace

        bar = self.book.get(key)
        if bar is None:
            return None
        v, _ = price(bar, True)
        if v is None:
            return bar
        if self.mode == "no_touch" and round(bar.high * 100) >= round(bar.up * 100):
            return replace(bar, bars=0)
        if self.mode == "no_cap" and v >= bar.up - 0.001:
            return replace(bar, bars=0)
        if self.mode == "worst":
            return replace(bar, vwap=bar.high)
        return bar


def run():
    days, _, m = inputs(full=True)
    d = [t for t in days if t >= START]
    entry = pd.read_parquet(OUT / "entry_eval.parquet")
    close = pd.read_parquet(OUT / "exit_eval.parquet")
    closed_limit = {
        (r.ts_code, r.dt)
        for r in entry.itertuples()
        if r.early_px >= r.up_limit - 0.001
    }
    plans = selections(entry)
    gated = {
        (r.ts_code, r.dt): r.sealed == 1 and r.p_delay > 0
        for r in close.itertuples()
        if r.dt >= START
    }
    rows = []
    for mode in ["normal", "skip_935_limit", "no_cap", "no_touch", "worst"]:
        plan = plans["combined"]
        if mode == "skip_935_limit":
            plan = {
                day: [x for x in symbols if (x, day) not in closed_limit]
                for day, symbols in plan.items()
            }
        for label, signal in [("sealed", None), ("gated", gated)]:
            nav, t = simulate(
                d,
                Restricted(m[936], mode),
                plan,
                50000,
                exit_market=m[931],
                hold_sealed=True,
                hold_decisions=signal,
            )
            s = pd.DataFrame(t)
            s.to_csv(OUT / f"stress_{mode}_{label}_orders.csv", index=False)
            pd.DataFrame(nav).to_csv(
                OUT / f"stress_{mode}_{label}_nav.csv", index=False
            )
            done = s[s.status == "sell"]
            rows.append(
                dict(
                    mode=mode,
                    exit=label,
                    n=len(done),
                    ret=nav[-1]["equity"] / 50000 - 1,
                    dd=min(r["drawdown"] for r in nav),
                    win=(done.pnl > 0).mean(),
                    exposure=sum(1 - r["cash"] / r["equity"] for r in nav) / len(nav),
                    top3=done.pnl.nlargest(3).sum(),
                    end_positions=nav[-1]["positions"],
                )
            )
    stats = pd.DataFrame(rows)
    stats.to_csv(OUT / "stress.csv", index=False)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    run()
