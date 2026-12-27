"""Audit 09:40 historical ranking and the effect of adding it to the stock account."""

from dataclasses import replace, dataclass
import pandas as pd
import numpy as np
from dh.data.duck import DERIVED_DIR, connect, src
from dh.research import (
    active_rotation as v8,
    breakout_v11 as v11,
    leader_v14,
    leader_v16,
    monster_ranker,
)
from dh.sim.minute_fills import Policy

OUT = DERIVED_DIR / "rank_audit"
KEY = ["dt", "ts_code"]


def ranked():
    risk = pd.read_parquet(leader_v14.RISK_CHIPS)

    def clean(df):
        merged = df.merge(risk, on=KEY, how="left", validate="m:1")
        return merged[leader_v14.minefield_mask(merged)]

    ranks = pd.read_parquet(monster_ranker.PRED_PATH)
    if "buyable41" not in ranks:
        raise ValueError("Rebuild 09:40 rankings before running this audit")
    pool = pd.read_parquet(monster_ranker.POOL_PATH)
    mature = pool.dt.ge("20250101") & pool.dt.le("20261204") & pool.dt15.notna()
    eligible = pool.loc[mature & pool.is_true_monster_entry, KEY]
    if not (monster_ranker.OUT / "wide" / monster_ranker.PRED_PATH.name).exists():
        monster_ranker.train_and_evaluate(wide=True)
    wide = pd.read_parquet(monster_ranker.OUT / "wide" / monster_ranker.PRED_PATH.name)
    eligible = eligible.sort_values(["ts_code", "dt"]).copy()
    eligible["event"] = (
        eligible.ts_code.ne(eligible.ts_code.shift())
        | pd.to_datetime(eligible.dt).diff().dt.days.gt(20)
    ).cumsum()
    eligible = eligible.merge(
        wide[KEY + ["rk"]].rename(columns={"rk": "wide_rank"}),
        on=KEY,
        how="left",
        validate="1:1",
    )
    best = ranks.groupby(KEY).rk.min().rename("best_rank").reset_index()
    recall = eligible.merge(best, on=KEY, how="left", validate="1:1")
    recall.to_csv(OUT / "recall.csv", index=False)
    regime = leader_v16.load_regime_with_macd()
    # Missing risk records remain admissible only in the historical replication.
    top = clean(pd.concat([ranks, wide], ignore_index=True))
    top["risk_known"] = top.in_alert.notna()
    top = top.sort_values(["dt", "track", "rk"]).drop_duplicates(["dt", "track"])
    top["bull"] = top.dt.map(regime.bull_macd).eq(True)
    obs = top[
        top.dt15.notna() & top.dt.le("20261204") & top.buyable41 & top.ret3_41.notna()
    ].copy()
    obs["half"] = obs.dt.str[:4] + np.where(obs.dt.str[4:6].le("06"), "H1", "H2")
    obs.to_csv(OUT / "top.csv", index=False)
    print(
        "eligible",
        len(recall),
        [recall.best_rank.le(k).sum() for k in [1, 3, 5]],
        recall.best_rank.notna().sum(),
    )
    print(
        obs.groupby(["track", "is_true_monster_entry"]).ret3_41.agg(
            ["size", "mean", "sum"]
        )
    )
    print(
        obs[obs.bull & obs.track.str.startswith("T2")]
        .groupby("half")
        .ret3_41.agg(["size", "mean"])
    )
    v12 = pd.read_csv(DERIVED_DIR / "leader_v12/growth_plan.csv", dtype={"dt": str})
    morning = pd.read_parquet(DERIVED_DIR / "multi_v9/candidates.parquet")
    morning = morning[morning.dt.isin(v12.loc[v12.decision.eq(35), "dt"])].copy()
    morning["score"] = 0.8 * morning.leader + 0.2 * morning.groupby("dt").learned.rank(
        pct=True
    )
    picked = (
        clean(morning)
        .sort_values(["dt", "score", "ts_code"], ascending=[True, False, True])
        .drop_duplicates("dt")
    )
    late = v12[v12.decision.eq(60)]
    veto = pd.concat([picked[KEY].assign(decision=35), clean(late)[KEY + ["decision"]]])
    morning_only = pd.concat([picked[KEY].assign(decision=35), late])
    return {
        "morning": morning_only,
        "only_late": pd.concat(
            [v12[v12.decision == 35], clean(late)[KEY + ["decision"]]]
        ),
        "base": v12,
        "veto": veto,
        "filtered": clean(v12)[KEY + ["decision"]],
    }, top


@dataclass
class WatchAllocation(v11.Sized):
    watch: frozenset = frozenset()

    def weight(self, code, d, dd):
        if (code, d) in self.watch:
            return 0.10
        return super().weight(code, d, dd)


def simulate():
    OUT.mkdir(exist_ok=True)
    plans, top = ranked()

    env, base, b, _ = v8.pf.prepare()
    days = env[0]
    top = top[top.dt.isin(days)]
    for track, g in top.groupby("track"):
        for suffix, sub in [("", g), ("_bull", g[g.bull])]:
            # Earlier signal has priority. A 10:00 signal can never veto a 09:40 order.
            plans[track[:2] + suffix] = (
                pd.concat([plans["veto"], sub[KEY].assign(decision=40)])
                .sort_values(["dt", "decision"])
                .drop_duplicates(KEY)
            )
        known = g[g.risk_known]
        plans[track[:2] + "_known"] = (
            pd.concat([plans["filtered"], known[KEY].assign(decision=40)])
            .sort_values(["dt", "decision"])
            .drop_duplicates(KEY)
        )
    v11.extend(env, list(plans.values()))
    allocation = WatchAllocation(
        b.roles,
        b.breadth,
        {},
        True,
        True,
        True,
        budget=0.30,
        portion=0.20,
        moving=v8.stops(),
    )
    rows = {}
    # Only observed outcomes are used for attribution after the replay.
    for name, p in plans.items():
        times = {
            (r.ts_code, r.dt): r.decision
            for r in p.itertuples()
            if r.ts_code not in base.get(r.dt, [])
        }
        opt = replace(
            allocation,
            watch=frozenset(k for k, t in times.items() if t == 40),
            late=frozenset(k for k, t in times.items() if t == 60),
        )
        for suffix, policy in [
            ("", Policy()),
            ("_stress", Policy(delay=1, participation=0.001, slippage=0.003)),
        ]:
            key = name + suffix
            rows[key], pnl = v8.simulate(
                env,
                base,
                opt,
                p,
                entry_times=times,
                policy=policy,
                save=key,
                output_dir=OUT,
                max_age=3,
                cache_horizon=len(days),
            )
            if name == "filtered" and not suffix:
                for k in (1, 3, 5):
                    rows[f"omit{k}"], _ = v8.simulate(
                        env,
                        base,
                        opt,
                        p,
                        entry_times=times,
                        policy=policy,
                        omit=set(pnl.nlargest(k).index),
                        max_age=3,
                        cache_horizon=len(days),
                    )
    results = pd.DataFrame(rows).T
    results.to_csv(OUT / "accounts.csv")
    print(results[["ret", "dd", "n", "h3"]].round(4))


def attribute(name):
    orders = pd.read_csv(OUT / f"{name}_orders.csv", dtype={"entry": str})
    buys = orders.loc[
        orders.side.eq("buy") & orders.qty.gt(0), ["entry", "code", "amount", "qty"]
    ]
    sales = (
        orders[orders.side.eq("sell")]
        .groupby(["entry", "code"])
        .agg(pnl=("pnl", "sum"), sold=("qty", "sum"))
    )
    trades = buys.join(sales, on=["entry", "code"], validate="1:1")
    with connect(4) as c:
        c.register("trades", trades)
        x = c.execute(
            f"""with cal as (select distinct trade_date from {src("daily")} where trade_date>='20250701'),
        sessions as (select trade_date,row_number() over(order by trade_date) i from cal),
        bars as (select d.ts_code,d.trade_date,d.close*a.adj_factor px,a.adj_factor adj,i,l.limit_times lt
        from {src("daily")} d join sessions using(trade_date)
        join {src("adj_factor")} a using(ts_code,trade_date)
        left join {src("limit_list_d")} l on d.ts_code=l.ts_code and d.trade_date=l.trade_date and l."limit"='U'
        where d.ts_code in (select code from trades))
        select t.*,count(distinct b.i) n,max(b.px)/(t.amount/t.qty*first(a.adj)) -1 peak,
        max(case when b.i<a.i+6 then b.lt else 0 end) boards
        from trades t left join bars a on a.ts_code=t.code and a.trade_date=t.entry
        left join bars b on b.ts_code=a.ts_code and b.i between a.i and a.i+15
        group by t.entry,t.code,t.amount,t.qty,t.sold,t.pnl"""
        ).fetch_df()
    x["group"] = np.select(
        [x.n.ne(16) | x.sold.ne(x.qty), x.peak.ge(0.50) | x.boards.ge(4)],
        ["unknown", "runner"],
        default="other",
    )
    x.to_csv(OUT / f"{name}_attribution.csv", index=False)
    print(x.groupby("group").pnl.agg(["size", "sum"]))


if __name__ == "__main__":
    simulate()
    attribute("filtered")
    attribute("filtered_stress")
