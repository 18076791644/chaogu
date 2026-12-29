"""On days after a sealed close, learn hold to tomorrow vs sell from 09:36."""

import pandas as pd
import lightgbm as lgb
from dh.research.fill_cache import PREV, OUT
from dh.research.timing_cache import CACHE
from dh.data.duck import connect, src

COLS = [
    "day_ret",
    "day_gap",
    "range_pct",
    "close_loc",
    "day_value",
    "late_return",
    "day_breadth",
    "morning_gain",
    "opening_gain",
    "from_open",
    "distance",
    "turn",
    "swing",
    "temp",
    "temp_chg",
    "prem_close",
    "breadth",
    "ld",
    "lu",
    "jj_rate_main",
]


def calendar():
    with connect(2) as c:
        return [
            d[0]
            for d in c.execute(
                f"""select cal_date from {src('trade_cal')}
        where exchange='SSE' and is_open=1 and cal_date between '20250205' and '20261225'
        order by 1"""
            ).fetchall()
        ]


def sentiment(days):
    state = pd.read_parquet(OUT.parent / "regime_daily.parquet")
    state = state[state.trade_date.isin(days)].copy()
    state["decision"] = state.trade_date.map(dict(zip(days, days[1:])))
    if state.trade_date.duplicated().any() or len(state) != len(days):
        raise ValueError("regime calendar mismatch")
    # Avoid retreat, and broad simultaneous weakness in leaders and the full market.
    state["risk"] = (state.state == "退潮") | (
        (state.prem_close < 0) & (state.breadth < 0.4)
    )
    return state


def panel(days, reg):
    z = pd.read_parquet(PREV / "exit_eval.parquet")
    s = z[z.sealed == 1][
        [
            "ts_code",
            "dt",
            "day_ret",
            "day_gap",
            "range_pct",
            "close_loc",
            "day_value",
            "late_return",
            "day_breadth",
        ]
    ].copy()
    s["decision"] = s.dt.map(dict(zip(days, days[1:])))
    s["known"] = s.dt.map(dict(zip(days, days[2:])))
    s = s.merge(
        reg[
            [
                "decision",
                "temp",
                "temp_chg",
                "prem_close",
                "breadth",
                "ld",
                "lu",
                "jj_rate_main",
            ]
        ],
        on="decision",
        validate="m:1",
    )
    with connect(3) as c:
        c.execute("set memory_limit='1600MB'")
        c.register("sigs", s)
        c.read_parquet(str(CACHE)).create_view("w")
        # Left joins on label windows: no exclusions based on future tradability at inference.
        frame = c.execute(
            f"""with needed as (
         select ts_code,decision trade_date from sigs union select ts_code,known from sigs),
         daily as materialized (select ts_code,trade_date,d.open,d.pre_close,a.adj_factor,l.down_limit
           from needed join {src('daily')} d using(ts_code,trade_date)
           left join {src('adj_factor')} a using(ts_code,trade_date)
           left join {src('stk_limit')} l using(ts_code,trade_date)),
         q as materialized (select * from w where n=5 and minutes=5 and vwap between lo-.005 and hi+.005 and lo>0)
         select s.*,o.last_px/b.pre_close-1 morning_gain,b.open/b.pre_close-1 opening_gain,
           o.last_px/b.open-1 from_open,o.last_px/o.vwap-1 distance,o.turnover as turn,
           (o.hi-o.lo)/b.pre_close swing,
           case when b.adj_factor>0 and e.adj_factor>0 and v.hi>b.down_limit+.005 and w2.hi>e.down_limit+.005
           then w2.vwap*e.adj_factor/(v.vwap*b.adj_factor)-1 end as target
         from sigs s join q o on o.ts_code=s.ts_code and o.day=s.decision and o.win=931
         join daily b on b.ts_code=s.ts_code and b.trade_date=s.decision
         left join q v on v.ts_code=s.ts_code and v.day=s.decision and v.win=936
         left join q w2 on w2.ts_code=s.ts_code and w2.day=s.known and w2.win=931
         left join daily e on e.ts_code=s.ts_code and e.trade_date=s.known
         where b.open>0 and b.pre_close>0 order by s.decision,s.ts_code"""
        ).fetch_df()
    if frame.duplicated(["ts_code", "decision"]).any():
        raise ValueError("duplicates")
    return frame


def forecast(df, out=OUT):
    folds = []
    for month, test in df[df.decision >= "20250701"].groupby(df.decision.str[:6]):
        tr = df[(df.known.fillna("99999999") < month + "01") & df.target.notna()]
        assert len(tr) > 300 and tr.known.max() < test.decision.min()
        model = lgb.LGBMRegressor(
            n_estimators=55,
            learning_rate=0.04,
            num_leaves=8,
            min_child_samples=75,
            reg_lambda=10,
            random_state=42,
            deterministic=True,
            force_col_wise=True,
            n_jobs=3,
            verbosity=-1,
        )
        model.fit(tr[COLS], tr.target)
        df.loc[test.index, "score"] = model.predict(test[COLS])
        folds.append(
            dict(month=month, last_label=tr.known.max(), n=len(tr), test=len(test))
        )
    model.booster_.save_model(str(out / "exit_last_fold.txt"))
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    df.to_parquet(out / "exit.parquet", index=False)
    test = df[df.score.notna()]
    print(
        "exit forecast",
        len(test),
        test.target.notna().sum(),
        test.score.corr(test.target, method="spearman"),
    )
    return {(r.ts_code, r.decision): r.score for r in test.itertuples()}


if __name__ == "__main__":
    days = calendar()
    forecast(panel(days, sentiment(days)))
