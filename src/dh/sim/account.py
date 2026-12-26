"""Cash account. Decide before the buy session, mark at the close, never discard open positions."""

from dataclasses import dataclass
from math import ceil, floor, isfinite


@dataclass(frozen=True)
class Bar:
    close: float
    adj: float
    up: float
    down: float
    vwap: float
    low: float
    high: float
    bars: int


def price(b, buy, slip=0.001):
    if b is None:
        return None, "no_daily"
    if b.bars != 5 or not all(isfinite(x) and x > 0 for x in (b.vwap, b.low, b.high)):
        return None, "missing_minutes"
    if not all(isfinite(x) and x > 0 for x in (b.up, b.down, b.adj)) or b.down >= b.up:
        return None, "invalid_reference"
    if not b.low - 0.005 <= b.vwap <= b.high + 0.005:
        return None, "bad_vwap"
    if buy and round(b.low * 100) >= round(b.up * 100):
        return None, "locked_up"
    if not buy and round(b.high * 100) <= round(b.down * 100):
        return None, "locked_down"
    # Slippage is a price penalty, not a reconstruction of actual order fills.
    if buy:
        return min(b.up, ceil(b.vwap * (1 + slip) * 100 - 1e-8) / 100), "buy"
    return max(b.down, floor(b.vwap * (1 - slip) * 100 + 1e-8) / 100), "sell"


def fee(amount, buy):
    return round(max(5.0, amount * 0.00025) + amount * (0.00001 if buy else 0.00051), 2)


def shares(budget, px, costs=True):
    qty = int(budget / px / 100) * 100
    while qty and qty * px + (fee(qty * px, True) if costs else 0) > budget:
        qty -= 100
    return qty


def outcome(code, i, days, market, *, exit_market=None, max_days=None):
    """Label for one hypothetical 10k order. Store when its outcome became knowable."""
    if i + 1 >= len(days):
        return None, None
    bar = market.get((code, days[i + 1]))
    px, _ = price(bar, True)
    if px is None or not (qty := shares(10000, px)):
        return None, None
    cost = qty * px + fee(qty * px, True)
    if exit_market is None:
        exit_market = market
    stop = min(len(days), i + 2 + max_days) if max_days else len(days)
    for j in range(i + 2, stop):
        sb = exit_market.get((code, days[j]))
        sell, _ = price(sb, False)
        if sell is not None:
            value = qty * sell * sb.adj / bar.adj
            return (value - fee(value, False)) / cost - 1, days[j]
    return None, None


def simulate(
    days,
    market,
    picks,
    capital=50000,
    slots=5,
    costs=True,
    *,
    exit_market=None,
    hold_sealed=False,
    hold_decisions=None,
):
    """picks maps execution day to ordered symbols. No intrawindow cash recycling."""
    if exit_market is None:
        exit_market = market
    slip = 0.001 if costs else 0.0
    cash = peak = float(capital)
    book, ledger, nav = {}, [], []
    for i, day in enumerate(days):
        available = cash
        vacancies = slots - len(book)
        owned = set(book)
        budget = (nav[-1]["equity"] if nav else capital) / slots
        for code, pos in list(book.items()):
            # Hold only on yesterday's information. A submitted exit stays pending.
            prev = market.get((code, days[i - 1]))
            if (
                not pos.get("pending")
                and i - pos["i"] < 5
                and prev
                and isfinite(prev.up)
                and isfinite(prev.close)
                and (
                    hold_decisions.get((code, days[i - 1]), False)
                    if hold_decisions is not None
                    else hold_sealed and round(prev.close * 100) == round(prev.up * 100)
                )
            ):
                continue
            pos["pending"] = True
            b = exit_market.get((code, day))
            px, status = price(b, False, slip)
            row = dict(
                day=day,
                code=code,
                side="sell",
                status=status,
                held=i - pos["i"],
                entry=pos["entry"],
            )
            ledger.append(row)
            if px is None:
                continue
            proceeds = pos["qty"] * px * b.adj / pos["adj"]
            charge = fee(proceeds, False) if costs else 0
            cash += proceeds - charge
            row.update(
                px=px,
                qty=pos["qty"],
                fee=charge,
                pnl=proceeds - charge - pos["cost"],
                cash=cash,
            )
            del book[code]
        for code in picks.get(day, []):
            row = dict(day=day, code=code, side="buy")
            ledger.append(row)
            if code in owned or code in book:
                row.update(status="held")
                continue
            if vacancies <= 0:
                row.update(status="no_slot")
                continue
            # Reserve an order slot even when no shares can be matched.
            vacancies -= 1
            b = market.get((code, day))
            px, status = price(b, True, slip)
            row.update(status=status)
            if px is None:
                continue
            qty = shares(min(budget, available), px, costs)
            if not qty:
                row.update(status="cash_or_lot")
                continue
            charge = fee(qty * px, True) if costs else 0
            cost = qty * px + charge
            cash -= cost
            available -= cost
            book[code] = dict(i=i, entry=day, qty=qty, cost=cost, adj=b.adj, mark=cost)
            row.update(qty=qty, px=px, fee=charge, cash=cash)
        stale = 0
        for code, pos in book.items():
            b = market.get((code, day))
            if b and isfinite(b.close * b.adj) and b.close > 0 and b.adj > 0:
                pos["mark"] = pos["qty"] * b.close * b.adj / pos["adj"]
            else:
                stale += 1
        equity = cash + sum(p["mark"] for p in book.values())
        peak = max(peak, equity)
        assert cash >= -1e-6 and len(book) <= slots
        nav.append(
            dict(
                day=day,
                equity=equity,
                cash=cash,
                positions=len(book),
                stale=stale,
                drawdown=equity / peak - 1,
                holdings=",".join(sorted(book)),
            )
        )
    return nav, ledger
