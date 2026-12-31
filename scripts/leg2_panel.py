"""Frozen leg 2 timing panel, with the original quarterly coefficients."""

import sys
from pathlib import Path
import pandas as pd
from dh.free_hold.features import build_state, QUERIES
from dh.free_v2.confirm import FACTORS, score_rank
from dh.free_v2.portfolio import canonical
from dh.free_v3.model import STATE, START, END, CHIPS, db, read, KEY, context


def pool(m):
    return m[
        m.heat.ge(0.8)
        & m.gain.between(-0.03, 0.04)
        & m.trend
        & m.bounce.ge(0.01)
        & (m.change5 < 0.08)
        & (m.relative > 0)
    ].copy()


def snapshot(c, t):
    # Legacy aliases denote the observation window; only complete windows pass.
    c.execute(
        f"""create temp table snap as select ts_code,dt,
      max(close) filter(minute_no={t}) px35,sum(amount) cash35,sum(vol) vol35,
      max(high) hi35,min(low) lo35,5 n35 from bars
      where dt between '{START}' and '{END}' and minute_no between 31 and {t}
      group by ts_code,dt having count(*)={t-30} and count(distinct minute_no)={t-30}"""
    )
    build_state(c)
    m = c.execute(QUERIES["morning"] + " order by dt,ts_code").df()
    s = c.execute(
        """select ts_code,dt,n35,px35,hi35,lo35,vol35,cash35,pre_close
        from snap join raw using(ts_code,dt)"""
    ).df()
    return m, s


def generate(out, times=(35, 33, 38, 40)):
    w = pd.read_csv(STATE / "ridge.csv").set_index("q")
    assert (w["last"] < w.cut).all()
    chips = pd.read_parquet(CHIPS, columns=KEY + FACTORS[:2]).rename(
        columns={"dt": "prev"}
    )
    raw = read("raw", END)
    cal = read("cal", END)
    for t in times:
        with db() as c:
            for k in ["raw", "bars", "cal"]:
                c.read_parquet(str(STATE / (k + ".parquet"))).create_view(k)
            m, s = snapshot(c, t)
        ctx = context(raw, cal, s)
        x = (
            canonical(m)
            .merge(chips, on=["ts_code", "prev"], how="left", validate="m:1")
            .merge(s[KEY + ["hi35", "lo35", "vol35"]], on=KEY, validate="1:1")
        )
        x["support"] = x.px * x.vol35 / x.cash5 - 1
        x["location"] = (x.px - x.lo35) / (x.hi35 - x.lo35).replace(0, float("nan"))
        ranks = x[FACTORS].round(9).groupby(x.dt).rank(pct=True).fillna(0.5)
        z = pd.concat(
            [
                score_rank(
                    g, ranks.loc[g.index], w.loc[str(q), FACTORS].to_numpy(float)
                )
                for q, g in x.groupby(pd.to_datetime(x.dt).dt.to_period("Q"))
            ]
        )
        p = pool(z)[KEY + ["leader", "total"]].merge(
            ctx[KEY + ["trap"]], on=KEY, validate="1:1"
        )
        if t == 35:
            old = pool(read("ranked", END))[KEY + ["leader", "total"]]
            for k in ["leader", "total"]:

                def order(f):
                    return f.sort_values(
                        ["dt", k, "ts_code"], ascending=[True, False, True]
                    )[KEY].reset_index(drop=True)

                pd.testing.assert_frame_equal(order(old), order(p))
        print(t, len(p), flush=True)
        p.to_parquet(out / f"pool{t}.parquet", index=False)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
