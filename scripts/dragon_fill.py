"""Execution only: sweep limited by observed quote, never by future prices."""

from math import floor, ceil, isfinite
from dh.sim.minute_fills import Policy, match

COST = (Policy(), Policy(delay=1, participation=0.001, slippage=0.003))


def cap(px, up, chase=0.03):
    return min(round(up * 100) - 1, floor(px * 100 * (1 + chase) + 1e-7))


def sweep(bars, observed, qty, limit, up, policy):
    quote = bars.get(observed)
    if not quote or quote.close >= up:
        return 0, 0.0, []
    if policy.delay:
        lag = bars.get(observed + 1)
        if not lag or lag.close >= up:
            return 0, 0.0, []
    left = qty
    value = 0.0
    detail = []
    for j in range(5):
        t = observed + 1 + policy.delay + j
        r = bars.get(t)
        if not r or not all(
            isfinite(v) and v > 0 for v in (r.low, r.high, r.amount, r.vol)
        ):
            continue
        if r.low >= up:
            if j == 0 and policy.delay:
                return 0, 0.0, []
            continue
        mid = r.amount / r.vol
        if (
            not r.low - 0.005 <= mid <= r.high + 0.005
            or max(r.low, mid) * 100 > limit + 1e-7
        ):
            continue
        px = min(limit, ceil(mid * 100 * (1 + policy.slippage) - 1e-8)) / 100
        n = min(left, int(r.vol * policy.participation) // 100 * 100)
        if n <= 0:
            continue
        detail.append((t, n, px))
        value += n * px
        left -= n
        if not left:
            break
    return qty - left, value, detail
