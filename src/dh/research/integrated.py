"""Multi-source observations and fixed-policy portfolio comparisons. No brokerage access."""

from dataclasses import replace
import os
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from dh.data.duck import connect, src, DERIVED_DIR
from dh.research import (
    leader_v14 as risk,
    leader_v13,
    active_rotation as v8,
    breakout_v11 as v11,
)
from dh.sim.minute_fills import Policy
from dh.research.context import context

OUT = DERIVED_DIR / "integrated"
KEY = ["dt", "ts_code"]
RISK = [
    "in_alert",
    "recent_high_shock",
    "unlock_14d_ratio",
    "recent_reduce",
    "block_min_disc",
]


def disclosures(c, keys):
    # Restrict announcement time and fiscal period, then choose latest period, latest release.
    c.register("requested", keys[KEY + ["prev"]].drop_duplicates())
    out = keys[KEY].copy()
    for table, values, actual in [
        ("fina_indicator_vip", "roe,debt_to_assets", False),
        ("cashflow_vip", "n_cashflow_act", True),
        ("income_vip", "total_revenue", True),
        ("balancesheet_vip", "total_assets", True),
        ("stk_holdernumber", "holder_num", False),
        ("forecast_vip", "p_change_min,p_change_max", False),
    ]:
        ann = "greatest(ann_date,f_ann_date)" if actual else "ann_date"
        filt = "and report_type='1'" if actual else ""
        agg = ",".join(f"median({k}) as {k}" for k in values.split(","))
        age = 120 if table == "forecast_vip" else 210
        condition = "" if table == "forecast_vip" else "and end_date<=r.prev"
        data = c.execute(
            f"""with reports as (
          select ts_code,end_date,{ann} published,{agg}
          from {src(table)} where length(ann_date)=8 {filt} group by 1,2,3)
          select r.dt,r.ts_code, published as {table}_date,{values}
          from requested r join reports s on s.ts_code=r.ts_code and published<=r.prev
          and try_strptime(published,'%Y%m%d')>=strptime(r.prev,'%Y%m%d')-interval {age} day
          {condition} qualify row_number() over(partition by r.ts_code,r.dt order by end_date desc,published desc)=1"""
        ).df()
        out = out.merge(data, on=KEY, how="left", validate="1:1")
    return out


def rank(x, col):
    return x.groupby("dt")[col].rank(pct=True).fillna(0.5)


def grade(x):
    x = x.copy()
    x["score"] = 0.8 * x.leader + 0.2 * rank(x, "learned")
    x["risk_known"] = x[RISK].notna().all(axis=1)
    x["clean"] = x.risk_known & risk.minefield_mask(x)
    x["auction_ok"] = x.auc_ticks.ge(10) & x[
        ["auc_imb_925", "auc_lift", "auc_cancel_drop", "auc_vol_growth"]
    ].notna().all(axis=1)
    x["auction_score"] = (
        (
            rank(x, "auc_imb_925")
            + rank(x, "auc_lift")
            + 1
            - rank(x, "auc_cancel_drop")
            + rank(x, "auc_vol_growth")
        )
        / 4
    ).where(x.auction_ok, 0.5)
    x["fundamental_score"] = (
        rank(x, "roe")
        + 1
        - rank(x, "debt_to_assets")
        + rank(x, "n_cashflow_act")
        + rank(x, "p_change_min")
    ) / 4
    x["support_score"] = rank(x, "support_5").where(x.chip_sum.notna(), 0.5)
    x["confirmation"] = (
        x[
            [
                "auction_score",
                "fundamental_score",
                "support_score",
                "flow_score",
                "industry_score",
                "capital_score",
                "attention_score",
            ]
        ]
        .fillna(0.5)
        .mean(axis=1)
    )
    return x


def enrich():
    x = pd.read_parquet(DERIVED_DIR / "multi_v9/candidates.parquet")
    if not x.prev.lt(x.dt).all():
        raise ValueError("Invalid candidate cutoff")
    with connect(4) as c:
        y = disclosures(c, x)
    for df in [
        y,
        pd.read_parquet(risk.RISK_CHIPS),
        pd.read_parquet(leader_v13.AUCTION_FEAT),
    ]:
        x = x.merge(df, how="left", on=KEY, validate="1:1")
    return grade(x)


def blended(x, weight=0.2):
    return (1 - weight) * x.score + weight * x.confirmation


def plans(x, raw=None):
    if raw is None:
        raw = pd.read_csv(DERIVED_DIR / "leader_v12/growth_plan.csv", dtype={"dt": str})
    late = raw[raw.decision.eq(60)].merge(
        pd.read_parquet(risk.RISK_CHIPS), on=KEY, how="left", validate="1:1"
    )
    late = late[late[RISK].notna().all(axis=1) & risk.minefield_mask(late)][
        KEY + ["decision"]
    ]
    days = raw.loc[raw.decision.eq(35), "dt"]

    def combine(p):
        return (
            pd.concat([p[KEY].assign(decision=35), late])
            .sort_values(["dt", "decision"])
            .drop_duplicates(KEY)
        )

    def pick(df):
        return df.sort_values(
            ["dt", "value", "ts_code"], ascending=[True, False, True]
        ).drop_duplicates("dt")

    a = x[x.dt.isin(days)].copy()
    original = a.merge(raw[raw.decision.eq(35)][KEY], on=KEY, validate="1:1")
    if len(original) != len(days):
        raise ValueError("Incomplete baseline coverage")
    result = {"filtered": combine(original[original.clean])}
    result["score_only"] = combine(pick(a.assign(value=a.score)).query("clean"))
    for feature in ["auction_score", "fundamental_score", "confirmation"]:
        for weight in [0.1, 0.2, 0.3] if feature == "confirmation" else [0.2]:
            winners = pick(
                a.assign(
                    value=(
                        blended(a, weight)
                        if feature == "confirmation"
                        else (1 - weight) * a.score + weight * a[feature]
                    )
                )
            )
            result[feature + str(round(weight * 100))] = combine(winners[winners.clean])
    return result


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    x = enrich()
    choices = plans(x)
    with connect() as c:
        calendar = c.execute(
            f"""select cal_date dt,pretrade_date prev from {src("trade_cal")}
            where exchange='SSE' and is_open=1 and cal_date between ? and ?""",
            [x.dt.min(), x.dt.max()],
        ).df()
    market = context(calendar)
    for threshold in [0.2, 0.3, 0.4]:
        active = market.loc[market.breadth_median.ge(threshold), "dt"]
        for weight in (10, 20, 30):
            plan = choices[f"confirmation{weight}"]
            suffix = "" if weight == 20 else f"_w{weight}"
            choices[f"breadth{int(threshold*100)}{suffix}"] = plan[plan.dt.isin(active)]
    env, base, b, _ = v8.pf.prepare()
    v11.extend(env, list(choices.values()))
    allocation = v11.Sized(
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
    rows = []
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        tmp = Path(tmp)
        market.to_parquet(tmp / "market.parquet", index=False)
        x.to_parquet(tmp / "observe.parquet", index=False)
        for name, p in choices.items():
            p.to_csv(tmp / f"{name}_plan.csv", index=False)
            times = {
                (r.ts_code, r.dt): r.decision
                for r in p.itertuples()
                if r.ts_code not in base.get(r.dt, [])
            }
            opt = replace(
                allocation, late=frozenset(k for k, t in times.items() if t == 60)
            )
            for label, policy in [
                ("normal", Policy()),
                ("stress", Policy(delay=1, participation=0.001, slippage=0.003)),
            ]:
                row, pnl = v8.simulate(
                    env,
                    base,
                    opt,
                    p,
                    entry_times=times,
                    policy=policy,
                    save=name + "_" + label,
                    output_dir=tmp,
                    max_age=3,
                    cache_horizon=len(env[0]),
                )
                if label == "normal" and name in (
                    "filtered",
                    "confirmation20",
                    "breadth20",
                    "breadth30",
                    "breadth40",
                ):
                    for k in [1, 3, 5]:
                        reduced, _ = v8.simulate(
                            env,
                            base,
                            opt,
                            p,
                            entry_times=times,
                            policy=policy,
                            max_age=3,
                            cache_horizon=len(env[0]),
                            omit=set(pnl.nlargest(k).index),
                        )
                        row[f"omit{k}"] = reduced["ret"]
                rows.append(dict(strategy=name, condition=label, **row))
        result = pd.DataFrame(rows)
        result.to_csv(tmp / "accounts.csv", index=False)
        print(
            result[["strategy", "condition", "ret", "dd", "h1", "h2", "h3"]]
            .round(4)
            .to_string(index=False)
        )
        # A reader must reject a mixed generation even when Windows holds one CSV open.
        marker = OUT / "publishing"
        with marker.open("x") as f:
            f.write(str(os.getpid()))
        for f in tmp.iterdir():
            os.replace(f, OUT / f.name)
        os.replace(marker, OUT / "published")


if __name__ == "__main__":
    run()
