"""Fixed watch lists, independent and continuous accounts, matched ablations."""

from dh.research.fill_cache import PREV, OUT, original, RAW, build
from dh.research.sell_open import calendar, sentiment, panel, forecast
from dh.research.period_gap import audit
from dh.sim.minute_fills import replay, Policy
from dh.sim.account import Bar
from dh.data.duck import connect, src
from dataclasses import replace
import pandas as pd


def load(days):
    orders = pd.concat([original(y, "orders") for y in ["2025H2", "2026"]])
    picks = orders[orders.side == "buy"].groupby("day").code.apply(list).to_dict()
    return market_data(days, picks, RAW)


def market_data(days, picks, raw):
    df = pd.read_parquet(raw)
    if df.duplicated(["ts_code", "day", "minute_no"]).any():
        raise ValueError("duplicate minute")
    paths = {}
    for r in df.itertuples(index=False):
        paths.setdefault((r.ts_code, r.day), {})[r.minute_no] = r
    del df
    keys = pd.DataFrame(
        sorted(
            {
                (code, t)
                for i, d in enumerate(days)
                for code in picks.get(d, [])
                for t in days[i : i + 16]
            }
        ),
        columns=["ts_code", "trade_date"],
    )
    with connect(3) as c:
        c.register("k", keys)
        ref = c.execute(
            f"""select ts_code,trade_date,d.close,a.adj_factor,l.up_limit,l.down_limit
          from k join {src('daily')} d using(ts_code,trade_date)
          left join {src('adj_factor')} a using(ts_code,trade_date)
          left join {src('stk_limit')} l using(ts_code,trade_date)"""
        ).fetchall()
    market = {
        (code, d): Bar(
            *(v if v is not None else float("nan") for v in vals), 0, 0, 0, 0
        )
        for code, d, *vals in ref
    }
    if len(ref) != len(market):
        raise ValueError("duplicate day")
    return market, paths, picks


def evaluate(days, data, risk, preds, policy, method, gate, capital, save=None):
    decisions = [] if save and method in ("model", "veto") else None
    nav, log = replay(
        days, *data, risk, preds, policy, method, gate, capital, decisions
    )
    if decisions is not None:
        pd.DataFrame(decisions).to_csv(OUT / (save + "_decisions.csv"), index=False)
    v = pd.DataFrame(nav)
    t = pd.DataFrame(log)
    if save:
        t.to_csv(OUT / (save + "_orders.csv"), index=False)
        v.to_csv(OUT / (save + "_nav.csv"), index=False)
    if "pnl" not in t:
        t["pnl"] = float("nan")
    pnl = t.groupby(["entry", "code"]).pnl.sum(min_count=1).dropna()
    partial = t.status.str.contains("partial").sum()
    return dict(
        capital=capital,
        method=method,
        gate=gate,
        signals=(t.side == "buy").sum(),
        filtered=(t.status == "risk").sum(),
        buys=t.status.isin(["buy", "partial_buy"]).sum(),
        closed=(t.status == "sell").sum(),
        partial=partial,
        open_end=v.positions.iloc[-1],
        stale=v.stale.sum(),
        ret=v.equity.iloc[-1] / capital - 1,
        dd=v.dd.min(),
        exposure=(1 - v.cash / v.equity).mean(),
        win=(pnl > 0).mean(),
        top3=pnl.nlargest(3).sum(),
        end=v.equity.iloc[-1],
        fees=t.get("fee", pd.Series(dtype=float)).sum(),
        missed=t.status.isin(["unfilled", "sealed_935"]).sum(),
        missing=t.status.isin(["missing_reference", "missing_day"]).sum(),
    )


def run():
    build()
    audit()
    days = calendar()
    reg = sentiment(days)
    risk = dict(zip(reg.decision, reg.risk))
    preds = forecast(panel(days, reg))
    data = load(days)
    base = Policy()
    out = []
    periods = {
        "2025H2": original("2025H2", "nav").day.tolist(),
        "2026": original("2026", "nav").day.tolist(),
        "continuous": [d for d in days if d >= "20250701"],
    }
    for label, span in periods.items():
        for cap in [10000, 20000, 50000, 100000]:
            for gate in [False, True]:
                for method in ["next", "sealed", "wait", "model", "veto"]:
                    save = f"{label}_{int(gate)}_{method}" if cap == 50000 else None
                    r = evaluate(span, data, risk, preds, base, method, gate, cap, save)
                    out.append(dict(period=label, **r))
    result = pd.DataFrame(out)
    result.to_csv(OUT / "summary.csv", index=False)
    print(
        result.query("capital==50000")[
            [
                "period",
                "method",
                "gate",
                "buys",
                "closed",
                "partial",
                "ret",
                "dd",
                "win",
                "exposure",
                "top3",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    scenarios = {
        "base": base,
        "minute_late": replace(base, delay=1),
        "low_capacity": replace(base, participation=0.001),
        "adverse": replace(base, adverse=True),
        "higher_cost": replace(base, slippage=0.003),
        "combined": Policy(0.001, 1, 0.003),
    }
    stress = []
    for label, span in periods.items():
        for trial, p in scenarios.items():
            for gate in [False, True]:
                for method in ["sealed", "model", "veto"]:
                    stress.append(
                        dict(
                            period=label,
                            scenario=trial,
                            **evaluate(span, data, risk, preds, p, method, gate, 50000),
                        )
                    )
    pd.DataFrame(stress).to_csv(OUT / "stress.csv", index=False)
    diagnostics(periods, data, risk, preds)


def diagnostics(periods, data, risk, preds):
    rows = []
    for label, span in periods.items():
        t = pd.read_csv(OUT / f"{label}_1_veto_orders.csv", dtype={"entry": str})
        gains = t.groupby(["code", "entry"]).pnl.sum().sort_values(ascending=False)
        for k in [1, 3]:
            omit = set(gains.index[:k])
            reduced = {
                d: [x for x in codes if (x, d) not in omit]
                for d, codes in data[2].items()
            }
            rows.append(
                dict(
                    period=label,
                    case=f"omit{k}",
                    **evaluate(
                        span,
                        (*data[:2], reduced),
                        risk,
                        preds,
                        Policy(),
                        "veto",
                        True,
                        50000,
                    ),
                )
            )
        for cut in [-0.005, -0.01, -0.015, -0.02]:
            rows.append(
                dict(
                    period=label,
                    case=f"cut{cut}",
                    **evaluate(
                        span,
                        data,
                        risk,
                        preds,
                        Policy(veto_cut=cut),
                        "veto",
                        True,
                        50000,
                    ),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "fragility.csv", index=False)
    # Rotate the prior-day calendar as a placebo; never used to choose live orders.
    days = periods["continuous"]
    flags = [risk[d] for d in days]
    placebo = []
    for shift in range(len(days)):
        fake = dict(zip(days, flags[shift:] + flags[:shift]))
        v, _ = replay(days, *data, fake, preds, Policy(), "veto", True)
        placebo.append(dict(shift=shift, ret=v[-1]["equity"] / 50000 - 1))
    pd.DataFrame(placebo).to_csv(OUT / "placebo.csv", index=False)


if __name__ == "__main__":
    run()
