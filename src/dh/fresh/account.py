"""Event-driven T+1 cash ledger. Only fill price and capacity are scenario-specific."""

from pathlib import Path
import sys
import duckdb
import pandas as pd
import numpy as np
from dh.sim.account import fee
from .extract import TIMES


def market(out, marks_root=None, *, ungated=False):
    with duckdb.connect() as c:
        c.execute("set threads=5;set memory_limit='5GB'")
        c.read_parquet(str((marks_root or out) / "marks.parquet")).create_view("d")
        c.read_parquet(str(out / "fit" / "scores_*.parquet")).create_view("scores")
        c.execute(
            "create view z as select * replace(alpha as edge) from scores"
            if ungated
            else "create view z as select * from scores"
        )
        days = [
            d
            for d, in c.execute(
                "select distinct dt from d where dt>='20250701' order by dt"
            ).fetchall()
        ]
        if len(days) != 364 or c.execute("select count(distinct dt) from z").fetchone()[
            0
        ] != len(days):
            raise ValueError("missing dates")
        condition = "eligible" if ungated else "eligible and edge>0"
        top = c.execute(
            f"""select * from z where {condition}
            qualify row_number() over(partition by dt,slot order by edge desc,ts_code)<=5
            order by dt,slot,edge desc,ts_code"""
        ).df()
        c.register("ranked", top)
        c.execute("create temp table universe as select distinct ts_code from ranked")
        # Keep only the selected instruments' paths. All candidates were scored before this cut.
        z = c.execute(
            """select dt,slot::int slot,ts_code,hold,sell,sell_qty,sell_stress,sell_stress_qty
                from z semi join universe using(ts_code)"""
        ).df()
        marks = c.execute(
            """select dt,ts_code,pre_close,close from d semi join universe using(ts_code)
              where dt>='20250701'"""
        ).df()
        events = c.execute(
            """with starts as (select dt,ts_code,day_id,board,lag(board) over w prior,
               lead(board,1) over w b1,lead(board,2) over w b2,lead(board,3) over w b3,lead(board,4) over w b4,
               lead(day_id,2) over w t2,lead(day_id,4) over w t4 from d
               window w as (partition by ts_code order by dt))
               select dt,ts_code,coalesce(b3 and b4 and t4=day_id+4,false) five from starts
               where dt>='20250701' and board and not prior and b1 and b2 and t2=day_id+2"""
        ).fetchall()
    codes = sorted(top.ts_code.unique())
    ix = {v: i for i, v in enumerate(codes)}
    unique = {d: j for j, d in enumerate(days)}
    arr = np.full((len(days), len(TIMES), len(codes), 5), np.nan)
    arr[
        z.dt.map(unique),
        z.slot.map(dict(zip(TIMES, range(len(TIMES))))),
        z.ts_code.map(ix),
    ] = z.iloc[:, 3:].values
    marks_arr = np.full((len(days), len(codes), 2), np.nan)
    marks_arr[marks.dt.map(unique), marks.ts_code.map(ix)] = marks.iloc[:, 2:].values
    picks = {
        (d, int(t)): list(g.itertuples(index=False))
        for (d, t), g in top.groupby(["dt", "slot"])
    }
    if not ungated:
        top.to_parquet(out / "ranked.parquet", index=False)
    return days, ix, arr, marks_arr, picks, events


def fraction(edge, downside, cap):
    # One-step quadratic utility with a fixed risk penalty, not a grid search on test NAV.
    return min(cap, max(0.0, edge) / (20 * max(downside, 0.0001)))


def simulate(
    data,
    *,
    stress=False,
    cost=1,
    cap=0.25,
    equal=False,
    fixed=False,
    slots=TIMES,
    omit=(),
    start="20250701",
):
    days, ix, quotes, marks, picks, events = data
    cash = 50000.0
    book = {}
    ledger = []
    nav = []
    stale = 0
    for i, d in enumerate(days):
        if d < start:
            continue
        for code, pos in book.items():
            prev = marks[i, ix[code], 0]
            if np.isfinite(prev) and prev > 0 and abs(prev - pos["mark"]) > 0.004:
                # Synthetic total return: cash value at previous close is preserved.
                raw = pos["qty"] * pos["mark"] / prev
                pos["qty"] = int(raw)
                cash += (raw - int(raw)) * prev
                pos["mark"] = prev
        equity = nav[-1]["equity"] if nav else 50000.0
        for j, t in enumerate(TIMES):
            if t not in slots:
                continue
            available = cash
            occupied = set(book)
            for code, pos in list(book.items()):
                if pos["i"] >= i:
                    continue
                row = quotes[i, j, ix[code]]
                if not pos["pending"] and not fixed and i - pos["i"] < 3 and row[0] > 0:
                    continue
                pos["pending"] = True
                px, volume = row[3:5] if stress else row[1:3]
                if not px > 0 or not volume > 0:
                    continue
                q = min(pos["qty"], int(volume))
                value = q * px
                fees = fee(value, False) * cost
                cash += value - fees
                basis = pos["basis"] * q / pos["qty"]
                pos["qty"] -= q
                pos["basis"] -= basis
                ledger.append(
                    dict(
                        day=d,
                        slot=t,
                        code=code,
                        entry=pos["entry"],
                        side="sell",
                        price=px,
                        qty=q,
                        fee=fees,
                        pnl=value - fees - basis,
                    )
                )
                if not pos["qty"]:
                    del book[code]
            for r in picks.get((d, t), []):
                code = r.ts_code
                if code in occupied or (d, code) in omit:
                    continue
                weight = cap if equal else fraction(r.edge, r.downside, cap)
                budget = min(weight * equity, available)
                # Fix the order before observing either execution bar.
                qty = int(budget / (r.px * 1.01 * 100)) * 100
                while (
                    qty > 0
                    and qty * r.px * 1.01 + fee(qty * r.px * 1.01, True) * cost > budget
                ):
                    qty -= 100
                if qty <= 0:
                    continue
                reserved = qty * r.px * 1.01 + fee(qty * r.px * 1.01, True) * cost
                available -= reserved
                px, vol = (
                    (r.buy_stress, r.buy_stress_qty) if stress else (r.buy, r.buy_qty)
                )
                got = min(qty, int(vol)) if px > 0 else 0
                value = px * got
                fees = fee(value, True) * cost if got else 0.0
                ledger.append(
                    dict(
                        day=d,
                        slot=t,
                        code=code,
                        entry=d,
                        side="buy",
                        price=px,
                        qty=got,
                        requested=qty,
                        fee=fees,
                        edge=r.edge,
                        downside=r.downside,
                        weight=weight,
                    )
                )
                if got:
                    cash -= value + fees
                    occupied.add(code)
                    book[code] = dict(
                        i=i,
                        entry=d,
                        qty=got,
                        mark=px,
                        basis=value + fees,
                        pending=False,
                    )
            if cash < -0.001:
                raise ValueError("negative cash")
        value = 0.0
        for code, pos in book.items():
            close = marks[i, ix[code], 1]
            if close > 0:
                pos["mark"] = close
            else:
                stale += 1
            value += pos["mark"] * pos["qty"]
        nav.append(
            dict(
                day=d, equity=cash + value, cash=cash, positions=",".join(sorted(book))
            )
        )
    v = pd.DataFrame(nav)
    l = pd.DataFrame(
        ledger,
        columns="day slot code entry side price qty requested fee edge downside weight pnl".split(),
    )
    live = l[(l.side == "buy") & l.qty.gt(0)]
    v["dd"] = v.equity / v.equity.cummax().clip(lower=50000) - 1
    held = {r.day: set(r.positions.split(",")) for r in v.itertuples()}
    ev = [(d, k, f) for d, k, f in events if d >= start]
    hits = [f for d, k, f in ev if k in held[d]]
    first = v[v.day < "20260101"]
    split = first.equity.iloc[-1] if len(first) else 50000
    months = v.groupby(v.day.str[:6]).equity.last()
    returns = months / months.shift(fill_value=50000) - 1
    stat = dict(
        ret=v.equity.iloc[-1] / 50000 - 1,
        dd=v.dd.min(),
        exposure=(1 - v.cash / v.equity).mean(),
        count=len(live),
        attempts=l.side.eq("buy").sum(),
        fees=l.fee.sum(),
        held=len(book),
        stale=stale,
        dev=split / 50000 - 1,
        later=v.equity.iloc[-1] / split - 1,
        positive=(returns > 0).sum(),
        worst=returns.min(),
        hit3=len(hits),
        total3=len(ev),
        hit5=sum(hits),
        total5=sum(f for _, _, f in ev),
    )
    return stat, v, l


def run(out, marks_root=None, diagnostic=True):
    data = market(out, marks_root)
    rows = []
    cases = dict(
        main={},
        same_weight=dict(equal=True),
        next_open=dict(fixed=True),
        am=dict(slots=TIMES[:2]),
        pm=dict(slots=TIMES[2:]),
        stress=dict(stress=True),
        fees2=dict(cost=2),
        cap20=dict(cap=0.2),
        cap30=dict(cap=0.3),
        restart=dict(start="20260101"),
        cash=dict(slots=()),
        omit5={},
    )
    for name, kw in cases.items():
        stat, v, l = simulate(data, **kw)
        if name == "main":
            cases["omit5"]["omit"] = set(
                l[l.side == "sell"]
                .groupby(["entry", "code"])
                .pnl.sum()
                .astype(float)
                .nlargest(5)
                .index
            )
        rows.append(dict(case=name, **stat))
        v.to_csv(out / f"{name}_nav.csv", index=False)
        l.to_csv(out / f"{name}_orders.csv", index=False)
    if marks_root is not None and diagnostic:
        data = market(out, marks_root, ungated=True)
        stat, v, l = simulate(data, equal=True)
        rows.append(dict(case="ungated_equal", **stat))
        v.to_csv(out / "ungated_nav.csv", index=False)
        l.to_csv(out / "ungated_orders.csv", index=False)
    r = pd.DataFrame(rows)
    r.to_csv(out / "results.csv", index=False)
    print(
        r[["case", "ret", "dd", "exposure", "count", "dev", "later", "hit3", "hit5"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
