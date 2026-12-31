"""Research-only V8 strict replay derived from dh.sim.minute_fills; no live hooks."""

from math import floor, isfinite
from dh.sim.minute_fills import valid, match, WindowRules
from dh.sim.account import shares, fee
from dragon_fill import sweep, cap as sweep_limit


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
    sweep_keys=frozenset(),
    legacy=False,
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
            # Last available sealed close keeps leg 1 locked, including beyond day five.
            # A pending liquidation is paused on a new sealed previous close.
            if (code, pos["entry"]) in sweep_keys:
                if valid(prev):
                    pos["last_sealed"] = sealed
                if pos.get("last_sealed", True):
                    continue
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
                    # Overlapping windows keep the *entire* earlier reservation until
                    # the later window ends. No future unfilled cash is reused.
                    if observed >= current + policy.delay + 5:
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
            if k in sweep_keys and not legacy:
                cap = sweep_limit(early.close, b.up)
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
            if k in sweep_keys and not legacy:
                n, value, detail = sweep(path, observed, qty, cap, b.up, policy)
                lag = path.get(observed + 1)
                arrival = path.get(observed + 2)
                log["delay_lock"] = bool(
                    policy.delay
                    and (
                        (lag and lag.close >= b.up) or (arrival and arrival.low >= b.up)
                    )
                )
            else:
                n, value, detail = match(
                    path, observed + 1, qty, cap, True, policy, scale
                )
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
