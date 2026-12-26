"""Conservative 1-minute execution approximation. No book/queue information."""

from dataclasses import dataclass
from math import ceil, floor, isfinite
from dh.sim.account import shares, fee


@dataclass(frozen=True)
class Policy:
    participation: float = 0.005
    delay: int = 0
    slippage: float = 0.001
    chase: float = 0.01
    skip_limit: bool = True
    veto_cut: float = -0.01
    adverse: bool = False


def match(bars, first, qty, limit, buy, policy):
    """Parent order at fixed limit. Only use full bars on the executable side.
    Buy in lots. Aggregate same-side fills before charging the minimum commission.
    """
    left = qty
    value = 0.0
    fills = []
    for minute in range(first + policy.delay, first + policy.delay + 5):
        r = bars.get(minute)
        if not r or not all(
            isfinite(v) and v > 0 for v in (r.low, r.high, r.amount, r.vol)
        ):
            continue
        mid = r.amount / r.vol
        if not r.low - 0.005 <= mid <= r.high + 0.005:
            continue
        if buy:
            if round(r.high * 100) > limit:
                continue
            if policy.adverse:
                mid = r.high
            px = min(limit, ceil(mid * (1 + policy.slippage) * 100 - 1e-8)) / 100
        else:
            if round(r.low * 100) < limit:
                continue
            if policy.adverse:
                mid = r.low
            px = max(limit, floor(mid * (1 - policy.slippage) * 100 + 1e-8)) / 100
        capacity = int(r.vol * policy.participation) // 100 * 100
        filled = min(capacity, left)
        if filled <= 0:
            continue
        value += filled * px
        left -= filled
        fills.append((minute, filled, px))
        if not left:
            break
    return qty - left, value, fills


def valid(b):
    return (
        b
        and all(isfinite(v) and v > 0 for v in (b.up, b.down, b.adj, b.close))
        and b.up > b.down
    )


def replay(
    days,
    market,
    minutes,
    picks,
    risk,
    forecasts,
    policy,
    exit_rule,
    filter_on,
    capital=50000,
    decisions=None,
):
    cash = peak = capital
    nav, ledger, book = [], [], {}
    for i, d in enumerate(days):
        available = cash
        slots = 5 - len(book)
        budget = (nav[-1]["equity"] if nav else capital) / 5
        held = set(book)
        for code, pos in list(book.items()):
            k = code, d
            prev = market.get((code, days[i - 1]))
            b = market.get(k)
            sealed = valid(prev) and round(prev.close * 100) == round(prev.up * 100)
            first = 31
            if sealed and not pos["pending"] and i - pos["i"] < 5:
                if exit_rule == "sealed":
                    continue
                if exit_rule in ("model", "veto"):
                    # No decision from this morning may be applied before 09:36.
                    first = 36
                    # Veto continuation only on a material predicted loss.
                    cutoff = policy.veto_cut if exit_rule == "veto" else 0.0
                    score = forecasts.get(k)
                    hold = (score is None and exit_rule == "veto") or (
                        score is not None and score > cutoff
                    )
                    if decisions is not None:
                        decisions.append(
                            dict(
                                code=code,
                                entry=pos["entry"],
                                day=d,
                                score=score,
                                cutoff=cutoff,
                                hold=hold,
                            )
                        )
                    if hold:
                        continue
                if exit_rule == "wait":
                    first = 36
            pos["pending"] = True
            log = dict(
                code=code,
                day=d,
                entry=pos["entry"],
                side="sell",
                first=first,
                held=i - pos["i"],
                requested=pos["qty"],
            )
            ledger.append(log)
            if not valid(b):
                log.update(status="missing_day")
                continue
            n, value, detail = match(
                minutes.get(k, {}),
                first,
                pos["qty"],
                round(b.down * 100) + 1,
                False,
                policy,
            )
            if not n:
                log.update(status="defer")
                continue
            value *= b.adj / pos["adj"]
            cost = pos["cost"] * n / pos["qty"]
            pos["cost"] -= cost
            pos["qty"] -= n
            charge = fee(value, False)
            cash += value - charge
            log.update(
                status="partial_sell" if pos["qty"] else "sell",
                qty=n,
                amount=value,
                fee=charge,
                pnl=value - charge - cost,
                detail=str(detail),
            )
            if not pos["qty"]:
                del book[code]
        for code in picks.get(d, []):
            k = code, d
            log = dict(day=d, code=code, side="buy", entry=d, first=36)
            ledger.append(log)
            if filter_on and risk.get(d, True):
                log.update(status="risk")
                continue
            if code in held or code in book or slots <= 0:
                log.update(status="held_or_full")
                continue
            slots -= 1
            b = market.get(k)
            path = minutes.get(k, {})
            early = path.get(35)
            if (
                not valid(b)
                or not early
                or not isfinite(early.close)
                or early.close <= 0
            ):
                log.update(status="missing_reference")
                continue
            if policy.skip_limit and round(early.close * 100) >= round(b.up * 100):
                log.update(status="sealed_935")
                continue
            cap = min(
                round(b.up * 100) - 1,
                floor(early.close * 100 * (1 + policy.chase) + 1e-7),
            )
            qty = shares(min(budget, available), cap / 100)
            log.update(requested=qty, limit=cap / 100)
            if not qty:
                log.update(status="cash_or_lot")
                continue
            n, value, detail = match(path, 36, qty, cap, True, policy)
            if not n:
                log.update(status="unfilled")
                continue
            charge = fee(value, True)
            cash -= value + charge
            available -= value + charge
            book[code] = dict(
                entry=d,
                i=i,
                qty=n,
                cost=value + charge,
                adj=b.adj,
                pending=False,
                mark=value,
            )
            log.update(
                status="buy" if n == qty else "partial_buy",
                qty=n,
                amount=value,
                fee=charge,
                detail=str(detail),
            )
        stale = 0
        for code, pos in book.items():
            b = market.get((code, d))
            if not valid(b):
                stale += 1
            else:
                pos["mark"] = pos["qty"] * b.close * b.adj / pos["adj"]
            if i - pos["i"] >= 15:
                raise ValueError("extend minute cache for prolonged suspension")
        equity = cash + sum(p["mark"] for p in book.values())
        peak = max(peak, equity)
        assert cash >= -1e-6 and len(book) <= 5
        nav.append(
            dict(
                day=d,
                cash=cash,
                equity=equity,
                dd=equity / peak - 1,
                stale=stale,
                positions=len(book),
                held=",".join(sorted(book)),
            )
        )
    pnl = sum(r.get("pnl", 0) for r in ledger)
    marked = sum(p["mark"] - p["cost"] for p in book.values())
    assert abs(nav[-1]["equity"] - capital - pnl - marked) < 0.01
    return nav, ledger
