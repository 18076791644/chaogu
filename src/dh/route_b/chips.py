"""Daily cost histogram on a fixed log-price grid, independent of future ranges."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from dh.free_hold.source import db, raw

CHIPS = ["free_winner_rate", "free_chip_conc", "free_support_5"]


@njit
def tri(x, l, m, h):
    if x < l:
        return 0.0
    if x >= h:
        return 1.0
    if x < m:
        return (x - l) ** 2 / ((h - l) * (m - l))
    return 1 - (h - x) ** 2 / ((h - l) * (h - m))


@njit
def recurse(ids, data):
    scale = 1000.0
    offset = 12000
    edges = np.exp((np.arange(24001) - offset) / scale)
    mass = np.zeros(24000)
    result = np.full((len(ids), 3), np.nan)
    left = right = 0
    for i in range(len(ids)):
        fresh = i == 0 or ids[i] != ids[i - 1]
        if fresh:
            mass[left : right + 1] = 0.0
            norm = 1.0
            init = False
        low, high, close, prev, amount, units, turn = data[i]
        norm *= close / prev
        if not (units > 0 and amount > 0 and np.isfinite(turn)):
            continue
        adj = norm / close
        l, h = low * adj, high * adj
        m = min(h, max(l, amount / units * adj))
        a = int(np.floor(np.log(l) * scale)) + offset
        b = int(np.floor(np.log(h) * scale)) + offset
        assert 0 <= a <= b < 24000
        if not init:
            left, right = a, b
            init = True
            t = 1.0
        else:
            t = min(0.99, max(0.0, turn / 100))
            left = min(left, a)
            right = max(right, b)
        cum = win = sup = 0.0
        q15 = q50 = q85 = 0.0
        old = 0.0
        for j in range(left, right + 1):
            v = mass[j] * (1 - t)
            if a <= j <= b:
                cur = 1.0 if j == b else tri(edges[j + 1], l, m, h)
                v += t * (cur - old)
                old = cur
            mass[j] = v
            if v <= 0:
                continue
            p = edges[j]
            step = edges[j + 1] - p
            if cum < 0.15 <= cum + v:
                q15 = p + (0.15 - cum) / v * step
            if cum < 0.50 <= cum + v:
                q50 = p + (0.50 - cum) / v * step
            if cum < 0.85 <= cum + v:
                q85 = p + (0.85 - cum) / v * step
            if p < norm:
                frac = min(1.0, (norm - p) / step)
                win += v * frac
                sup += v * max(0.0, frac - max(0.0, (0.95 * norm - p) / step))
            cum += v
        assert abs(cum - 1) < 1e-8
        result[i, 0] = win
        result[i, 1] = (q85 - q15) / q50
        result[i, 2] = sup
    return result


def calculate(x):
    x = x.sort_values(["ts_code", "dt"]).reset_index(drop=True)
    out = x[["ts_code", "dt"]].copy()
    values = x[
        ["low", "high", "close", "pre_close", "amount", "units", "turnover_ratio"]
    ].to_numpy(dtype=float)
    out[CHIPS] = recurse(pd.factorize(x.ts_code)[0], values)
    out["warm"] = pd.to_datetime(x.dt) >= pd.to_datetime(
        x.groupby("ts_code").dt.transform("min")
    ) + pd.DateOffset(years=2)
    out.loc[~out.warm, CHIPS] = np.nan
    return out


def load(end="20261225"):
    with db() as c:
        raw(c, "daily")
        raw(c, "daily_basic")
        return c.execute(
            """select d.ts_code,d.trade_date dt,d.open,d.low,d.high,d.close,d.pre_close,d.amount*1000 amount,d.vol*100 units,b.turnover_rate turnover_ratio
   from daily d left join daily_basic b using(ts_code,trade_date) where d.trade_date between '20220101' and ?
   and (d.ts_code like '60%.SH' or d.ts_code like '00%.SZ') and d.close>0 and d.pre_close>0 and d.low>0""",
            [end],
        ).df()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    z = calculate(load())
    print(len(z), z.dt.min(), z.dt.max(), z[z.dt == "20261225"][CHIPS].describe())
    z.to_parquet(out / "chips.parquet", index=False)
