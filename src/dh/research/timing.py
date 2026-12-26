"""Frozen signal timing study. Choose on 2025 only. Restart accounts for 2026."""

from itertools import product
import pandas as pd
from dh.sim.account import Bar, simulate
from dh.data.duck import connect, src
from dh.research.attribution import audit, BASE
from dh.research.timing_cache import build, OUT, CACHE, WINDOWS


def inputs(full=False):
    signals = pd.read_parquet(BASE / "signals.parquet")
    ranked = signals[signals.pred > 0].sort_values(
        ["pred", "ts_code"], ascending=[False, True]
    )
    picks = (
        ranked.groupby("buy_day").ts_code.apply(lambda x: list(x.iloc[:5])).to_dict()
    )
    if full:
        picks = signals.groupby("buy_day").ts_code.apply(list).to_dict()
    windows = (931, 936, 1451) if full else WINDOWS
    with connect(3) as c:
        c.execute("set memory_limit='1700MB'")
        days = [
            a[0]
            for a in c.execute(
                f"""select cal_date from {src('trade_cal')}
          where exchange='SSE' and is_open=1 and cal_date between ? and ? order by 1""",
                [signals.buy_day.min(), signals.buy_day.max()],
            ).fetchall()
        ]
        needed = pd.DataFrame(
            sorted(
                {
                    (code, d)
                    for i, day in enumerate(days)
                    for code in picks.get(day, [])
                    for d in days[i : i + 16]
                }
            ),
            columns=["ts_code", "trade_date"],
        )
        c.register("needed_df", needed)
        c.read_parquet(str(CACHE)).create_view("w")
        daily = c.execute(
            f"""select ts_code,trade_date,d.close,a.adj_factor,l.up_limit,l.down_limit
            from needed_df join {src('daily')} d using(ts_code,trade_date)
            left join {src('adj_factor')} a using(ts_code,trade_date)
            left join {src('stk_limit')} l using(ts_code,trade_date)"""
        ).fetch_df()
        bars = c.execute(
            """select w.ts_code,w.day,win,vwap,lo,hi,n,minutes from w
            semi join needed_df k on w.ts_code=k.ts_code and w.day=k.trade_date where win in (select unnest(?))""",
            [list(windows)],
        ).fetch_df()
    if (
        daily.duplicated(["ts_code", "trade_date"]).any()
        or bars.duplicated(["ts_code", "day", "win"]).any()
    ):
        raise ValueError("duplicate observations")
    nan = float("nan")
    blank = {
        (code, day): Bar(*vals, nan, nan, nan, 0)
        for code, day, *vals in daily.itertuples(index=False, name=None)
    }
    markets = {t: blank.copy() for t in windows}
    for code, day, t, mid, low, high, n, minutes in bars.itertuples(
        index=False, name=None
    ):
        b = blank.get((code, day))
        if b and n == minutes == 5:
            markets[t][code, day] = Bar(b.close, b.adj, b.up, b.down, mid, low, high, n)
    return days, picks, markets


BASELINE = (931, 931, False)


def evaluate(days, picks, markets, config, save=None, capital=50000):
    entry, exit_, hold = config
    nav, ledger = simulate(
        days,
        markets[entry],
        picks,
        capital,
        exit_market=markets[exit_],
        hold_sealed=hold,
    )
    t = pd.DataFrame(
        ledger,
        columns=[
            "day",
            "code",
            "side",
            "status",
            "held",
            "entry",
            "px",
            "qty",
            "fee",
            "pnl",
            "cash",
        ],
    )
    v = pd.DataFrame(nav)
    if t.held.max() >= 15:
        raise ValueError("超出缓存持有窗口，请扩展缓存后重试")
    if save:
        t.to_csv(OUT / f"{save}_orders.csv", index=False)
        v.to_csv(OUT / f"{save}_nav.csv", index=False)
    sales = t[t.status == "sell"]
    return dict(
        entry=entry,
        exit=exit_,
        hold=hold,
        capital=capital,
        closed=len(sales),
        win=(sales.pnl > 0).mean(),
        equity=v.equity.iloc[-1],
        ret=v.equity.iloc[-1] / capital - 1,
        dd=v.drawdown.min(),
        exposure=(1 - v.cash / v.equity).mean(),
        fees=t.fee.sum(),
        blocked=(t.status == "locked_up").sum(),
        missing=t.status.isin(
            ["missing_minutes", "bad_vwap", "no_daily", "invalid_reference"]
        ).sum(),
        open_end=v.positions.iloc[-1],
        stale=v.stale.sum(),
    )


def choose(dev):
    # Require activity so a few lucky fills cannot win by default.
    minimum = max(100, dev[BASELINE]["closed"] * 0.6)
    return max(
        (k for k, v in dev.items() if v["closed"] >= minimum),
        key=lambda k: (dev[k]["equity"], dev[k]["dd"]),
    )


def run():
    build()
    audit()
    days, picks, m = inputs()
    replay = evaluate(days, picks, m, BASELINE)
    original = pd.read_csv(BASE / "positive_50000_nav.csv")
    assert abs(original.equity.iloc[-1] - replay["equity"]) < 0.01, "旧账户未复现"
    dev_days = [d for d in days if d < "20260101"]
    check_days = [d for d in days if d >= "20260101"]
    dev = {
        k: evaluate(dev_days, picks, m, k)
        for k in product(WINDOWS, WINDOWS, [False, True])
    }
    best = choose(dev)
    print("2025 choice", best)
    grid = pd.DataFrame(dev.values()).sort_values("equity", ascending=False)
    grid.to_csv(OUT / "selection_2025.csv", index=False)
    print(grid.head(5).to_string(index=False))
    variants = {
        "base": BASELINE,
        "entry": (best[0], 931, False),
        "exit": (931, best[1], best[2]),
        "joint": best,
    }
    rows = []
    for year, interval in [("2025", dev_days), ("2026", check_days)]:
        for name, k in variants.items():
            rows.append(
                dict(
                    year=year,
                    variant=name,
                    **evaluate(interval, picks, m, k, f"{name}_{year}"),
                )
            )
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(OUT / "split.csv", index=False)
    checks = [
        dict(variant=name, **evaluate(check_days, picks, m, k, capital=cap))
        for cap in [10000, 20000, 50000, 100000]
        for name, k in [("base", BASELINE), ("joint", best)]
    ]
    pd.DataFrame(checks).to_csv(OUT / "capital.csv", index=False)


if __name__ == "__main__":
    run()
