"""Reconcile the original 50k ledgers against unrounded minute VWAP and daily marks."""

import pandas as pd
from dh.data.duck import DERIVED_DIR, connect, src
from dh.research.timing_cache import OUT

BASE = DERIVED_DIR / "account_v1"


def split(trades):
    t = trades.copy()
    t["intraday"] = (t.close - t.entry_mid) * t.qty
    t["gap"] = (t.exit_open * t.factor - t.close) * t.qty
    t["morning"] = (t.exit_mid - t.exit_open) * t.factor * t.qty
    t["slip"] = (
        (t.entry_mid - t.entry_fill) + (t.exit_fill - t.exit_mid) * t.factor
    ) * t.qty
    t["cost"] = -t.fees
    t["net"] = t[["intraday", "gap", "morning", "slip", "cost"]].sum(axis=1)
    if not (abs(t.net - t.pnl) < 0.001).all():
        raise ValueError("逐笔损益不平")
    return t


def audit():
    OUT.mkdir(exist_ok=True)
    merged = []
    for name in ["rule", "model", "positive"]:
        x = pd.read_csv(
            BASE / f"{name}_50000_orders.csv", dtype={"day": str, "entry": str}
        )
        x["strategy"] = name
        merged.append(x)
    orders = pd.concat(merged, ignore_index=True)
    keys = (
        orders[["day", "code"]]
        .drop_duplicates()
        .rename(columns={"day": "trade_date", "code": "ts_code"})
    )
    with connect(3) as c:
        c.execute("set memory_limit='1500MB'")
        c.register("keys_df", keys)
        c.read_parquet(
            str(DERIVED_DIR / "open_vwap_202407_202612.parquet")
        ).create_view("v")
        ref = c.execute(
            f"""select ts_code as code,trade_date as day,d.open,d.close,d.pre_close,l.up_limit,a.adj_factor,v.open_vwap
        from keys_df join {src('daily')} d using(ts_code,trade_date)
        left join {src('stk_limit')} l using(ts_code,trade_date)
        left join {src('adj_factor')} a using(ts_code,trade_date)
        left join v using(ts_code,trade_date)"""
        ).fetch_df()
    trades = orders.merge(ref, on=["code", "day"], how="left", validate="m:1")
    entries = trades.query("status=='buy'").copy()
    exits = trades.query("status=='sell'").copy()
    stats = []
    for name, t in entries.groupby("strategy"):
        sold = exits[exits.strategy == name]
        remaining = t[
            ~t.set_index(["code", "day"]).index.isin(
                sold.set_index(["code", "entry"]).index
            )
        ]
        nav = pd.read_csv(BASE / f"{name}_50000_nav.csv")
        assert (remaining.day == str(nav.day.iloc[-1])).all(), "需要跨日估值"
        mark = ((remaining.close - remaining.px) * remaining.qty - remaining.fee).sum()
        assert abs(50000 + sold.pnl.sum() + mark - nav.equity.iloc[-1]) < 0.01
        stats.append(
            dict(
                strategy=name,
                open_mark=mark,
                closed=sold.pnl.sum(),
                final=nav.equity.iloc[-1],
            )
        )
    pd.DataFrame(stats).to_csv(OUT / "reconcile.csv", index=False)
    entries = entries.drop(columns=["entry", "pnl", "held", "open"]).rename(
        columns={
            "day": "entry",
            "px": "entry_fill",
            "open_vwap": "entry_mid",
            "fee": "buy_fee",
        }
    )
    exits = exits[
        [
            "strategy",
            "entry",
            "code",
            "day",
            "open",
            "open_vwap",
            "px",
            "fee",
            "held",
            "pnl",
            "adj_factor",
        ]
    ].rename(
        columns={
            "open": "exit_open",
            "open_vwap": "exit_mid",
            "px": "exit_fill",
            "adj_factor": "exit_factor",
        }
    )
    z = exits.merge(entries, on=["strategy", "entry", "code"], validate="1:1")
    assert len(z) == len(exits)
    z["fees"] = z.buy_fee + z.fee
    z["factor"] = z.exit_factor / z.adj_factor
    z["sealed"] = z.close.round(2) == z.up_limit.round(2)
    z = split(z)
    z.to_csv(OUT / "closed_trades.csv", index=False)
    for groups in [["strategy"], ["strategy", "sealed"], ["strategy", "held"]]:
        result = z.groupby(groups).agg(
            n=("net", "size"),
            **{
                k: (k, "sum")
                for k in ["intraday", "gap", "morning", "slip", "cost", "net"]
            },
        )
        result.to_csv(OUT / ("_".join(groups) + ".csv"))
        print(result.round(2).to_string())
    return z


if __name__ == "__main__":
    audit()
