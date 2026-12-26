"""Reconcile prior account ledgers; avoid calendar boundary leakage."""

import pandas as pd
from dh.research.fill_cache import PREV, OUT, original


def audit():
    OUT.mkdir(exist_ok=True)
    x = pd.read_parquet(PREV / "entry_eval.parquet")
    z = pd.read_parquet(PREV / "exit_eval.parquet")
    state = pd.read_parquet(OUT.parent / "regime_daily.parquet").sort_values(
        "trade_date"
    )
    state["dt"] = state.trade_date.shift(-1)
    groups = []
    comparisons = []
    for y in ("2025H2", "2026"):
        dates = original(y, "nav").day.tolist()
        t = original(y, "orders")
        pool = x[x.dt.isin(dates)].copy()
        # Exclude next-year observations from period comparisons.
        pool.loc[~pool.next_day.isin(dates), "premium"] = float("nan")
        pool = pool.merge(
            z[z.dt.isin(dates)][["ts_code", "dt", "sealed"]].rename(
                columns={"dt": "next_day", "sealed": "follow"}
            ),
            how="left",
            on=["ts_code", "next_day"],
            validate="m:1",
        )
        a = t[t.status == "buy"][["day", "code", "qty", "px", "fee"]].merge(
            pool, left_on=["day", "code"], right_on=["dt", "ts_code"], validate="1:1"
        )
        a = a.merge(
            t[t.status == "sell"][["entry", "code", "pnl", "held"]],
            left_on=["day", "code"],
            right_on=["entry", "code"],
            how="left",
            validate="1:1",
        )
        a = a.merge(state[["dt", "state"]], on="dt", how="left", validate="m:1")
        assert len(a) == sum(t.status == "buy")
        a["period"] = y
        a["class"] = a.apply(
            lambda r: (
                "未平仓"
                if pd.isna(r.pnl)
                else "封板" if r.seal else ("炸板" if r.touch else "未触板")
            ),
            axis=1,
        )
        a["book_pnl"] = a.pnl
        for i, row in a[a.pnl.isna()].iterrows():
            last = z[(z.dt == dates[-1]) & (z.ts_code == row.code)].iloc[0]
            a.loc[i, "book_pnl"] = (
                last.final_px * last.adj_factor / row.adj_factor - row.px
            ) * row.qty - row.fee
        assert abs(a.book_pnl.sum() + 50000 - original(y, "nav").equity.iloc[-1]) < 0.01
        groups.append(
            a[
                [
                    "period",
                    "day",
                    "code",
                    "class",
                    "state",
                    "held",
                    "premium",
                    "follow",
                    "book_pnl",
                ]
            ]
        )
        for name, s in [("pool", pool), ("fills", a)]:
            sealed = s[s.seal == 1]
            comparisons.append(
                dict(
                    period=y,
                    scope=name,
                    n=len(s),
                    seal=s.seal.mean(),
                    continue_n=sealed.follow.count(),
                    continued=sealed.follow.sum(),
                    continuation=sealed.follow.mean(),
                    premium=sealed.premium.mean(),
                )
            )
    df = pd.concat(groups, ignore_index=True)
    df.to_csv(OUT / "bridge.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "follow.csv", index=False)
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(df.groupby(["period", "class"]).book_pnl.agg(["size", "sum"]))
    return df


if __name__ == "__main__":
    audit()
