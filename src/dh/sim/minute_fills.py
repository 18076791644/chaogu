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


@dataclass(frozen=True)
class WindowRules:
    release_rejections: bool = False
    reserve_cash: bool = False
    late_reserve: float = 0.0


def match(bars, first, qty, limit, buy, policy, scale=100):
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
        if not r.low - 0.5 / scale <= mid <= r.high + 0.5 / scale:
            continue
        if buy:
            if round(r.high * scale) > limit:
                continue
            if policy.adverse:
                mid = r.high
            px = min(limit, ceil(mid * (1 + policy.slippage) * scale - 1e-8)) / scale
        else:
            if round(r.low * scale) < limit:
                continue
            if policy.adverse:
                mid = r.low
            px = max(limit, floor(mid * (1 - policy.slippage) * scale + 1e-8)) / scale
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
    overlay=None,
    entry_caps=None,
    cache_horizon=15,
    entry_times=None,
    exit_clock=None,
    independent=frozenset(),
    window_rules=None,
):
    cash = peak = capital
    nav, ledger, book = [], [], {}
    for i, d in enumerate(days):
        available = cash
        slots = 5 - len(book)
        budget = (nav[-1]["equity"] if nav else capital) / 5
        held = set(book)
        equity0 = budget * 5
        dd0 = equity0 / peak - 1
        funds = overlay.funds if overlay else ()
        target = overlay.targets.get(d) if overlay else None
        for code, pos in list(book.items()):
            k = code, d
            prev = market.get((code, days[i - 1]))
            b = market.get(k)
            sealed = valid(prev) and round(prev.close * 100) == round(prev.up * 100)
            fund = code in funds
            trim = False
            requested = pos["qty"]
            first = 31
            if fund:
                if target == code and not pos["pending"]:
                    continue
                first = 36
                sealed = False
            custom = None
            if exit_clock is not None and not fund and not pos["pending"]:
                custom = exit_clock(
                    code, d, i - pos["i"], pos, b, minutes.get(k, {}), sealed
                )
            if custom is not None:
                if custom == 0:
                    continue
                first = custom
            elif sealed and not pos["pending"] and i - pos["i"] < 5:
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
                        if (
                            not overlay
                            or not overlay.trim
                            or pos.get("trimmed")
                            or requested < 200
                        ):
                            continue
                        early = minutes.get(k, {}).get(35)
                        if not early or not valid(b) or not 0 < early.close < b.up:
                            continue
                        if (
                            early.close * b.adj / pos["adj"] * requested
                            < pos["cost"] * 1.10
                        ):
                            continue
                        trim = True
                        requested = max(100, requested // 300 * 100)
                if exit_rule == "wait":
                    first = 36
            pos["pending"] = not trim
            log = dict(
                code=code,
                day=d,
                entry=pos["entry"],
                side="sell",
                first=first,
                held=i - pos["i"],
                requested=requested,
                trim=trim,
            )
            ledger.append(log)
            if not valid(b):
                log.update(status="missing_day")
                continue
            n, value, detail = match(
                minutes.get(k, {}),
                first,
                requested,
                round(b.down * (1000 if fund else 100)) + 1,
                False,
                policy,
                1000 if fund else 100,
            )
            if not n:
                log.update(status="defer")
                continue
            if trim:
                pos["trimmed"] = True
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
        orders = list(picks.get(d, []))
        if target and not held.intersection(funds):
            orders.append(target)
        if entry_times:
            orders.sort(key=lambda code: entry_times.get((code, d), 35))
        pending_slots = 0
        committed = 0.0
        rules = window_rules or WindowRules()
        current = None
        for code in orders:
            fund = code in funds
            scale = 1000 if fund else 100
            k = code, d
            observed = entry_times.get(k, 35) if entry_times else 35
            if current is not None and observed != current:
                # Separate decision windows must not overlap open orders.
                if rules.reserve_cash or rules.release_rejections:
                    if observed < current + policy.delay + 5:
                        raise ValueError("overlapping order windows")
                    slots += pending_slots
                    pending_slots = 0
                    committed = 0.0
            current = observed
            reserve = rules.late_reserve if observed == 35 else 0.0
            log = dict(day=d, code=code, side="buy", entry=d, first=observed + 1)
            ledger.append(log)
            if not fund and filter_on and risk.get(d, True) and k not in independent:
                log.update(status="risk")
                continue
            if code in held or code in book or slots <= 0:
                log.update(status="held_or_full")
                continue
            if reserve and slots <= 1:
                log.update(status="reserved_slot")
                continue
            if not rules.release_rejections:
                slots -= 1
            b = market.get(k)
            path = minutes.get(k, {})
            early = path.get(observed)
            if (
                not valid(b)
                or not early
                or not isfinite(early.close)
                or early.close <= 0
            ):
                log.update(status="missing_reference")
                continue
            if policy.skip_limit and round(early.close * scale) >= round(b.up * scale):
                log.update(status="sealed_935")
                continue
            cap = min(
                round(b.up * scale) - 1,
                floor(early.close * scale * (1 + policy.chase) + 1e-7),
            )
            if entry_caps and k in entry_caps:
                cap = min(cap, entry_caps[k])
            weight = overlay.weight(code, d, dd0) if overlay else 0.2
            log.update(weight=weight)
            spendable = max(0.0, available - committed - equity0 * reserve)
            qty = shares(min(equity0 * weight, spendable), cap / scale)
            log.update(requested=qty, limit=cap / scale)
            if not qty:
                log.update(status="cash_or_lot")
                continue
            if rules.release_rejections:
                slots -= 1
            if rules.reserve_cash:
                # A concurrent order cannot spend the difference before execution.
                limit_value = qty * cap / scale
                committed += limit_value + fee(limit_value, True)
            n, value, detail = match(path, observed + 1, qty, cap, True, policy, scale)
            if not n:
                if rules.release_rejections:
                    pending_slots += 1
                log.update(status="unfilled")
                continue
            charge = fee(value, True)
            cash -= value + charge
            available -= value + charge
            if rules.reserve_cash:
                committed -= value + charge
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
            if code not in funds and i - pos["i"] >= cache_horizon:
                raise ValueError(f"extend minute cache for {code} from {pos['entry']}")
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
                fund_value=sum(
                    pos["mark"] for code, pos in book.items() if code in funds
                ),
                held=",".join(sorted(book)),
            )
        )
    pnl = sum(r.get("pnl", 0) for r in ledger)
    marked = sum(p["mark"] - p["cost"] for p in book.values())
    assert abs(nav[-1]["equity"] - capital - pnl - marked) < 0.01
    return nav, ledger
