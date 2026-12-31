"""All fourth closes inside the training window only. No forward outcome in features."""

import pandas as pd
import numpy as np
from dragon_data import ROOT, TRAIN, CUT, conn
from dragon_fill import cap, COST, sweep, match


def save(df, name):
    df.to_csv(ROOT / (name + ".csv"), index=False, lineterminator="\n")


def profile():
    with conn() as c:
        c.read_parquet(str(ROOT / "train/daily.parquet")).create_view("d")
        c.read_parquet(str(ROOT / "train/am*.parquet")).create_view("m")
        all4 = c.execute(
            "select ts_code,dt fourth from d where height=4 and dt between ? and ? order by dt,ts_code",
            [TRAIN, CUT],
        ).df()
        save(all4, "fourth")
        x = c.execute(
            """select e.ts_code,e.dt fourth,b.dt,b.height,b.open/b.pre_close-1 gap,b.oneprice,b.pre_close,b.up_limit,p.cash prior_cash
        from d e join d b on b.ts_code=e.ts_code and b.i in (e.i-2,e.i-1)
        join d p on p.ts_code=b.ts_code and p.dt=b.prev
        where e.height=4 and e.dt between ? and ? and b.dt>=? order by e.dt,e.ts_code,b.height""",
            [TRAIN, CUT, TRAIN],
        ).df()
        assert (
            not x.duplicated(["ts_code", "fourth", "height"]).any()
            and x.fourth.max() <= CUT
        )
        x["bucket"] = np.select(
            [x.oneprice, x.gap < -0.03 - 1e-10, x.gap <= 0.07 + 1e-10],
            ["oneprice", "below", "window"],
            "above",
        )
        save(x, "events")
        keys = x[x.bucket == "window"]
        c.register("keys", keys)
        q = c.execute(
            "select * from m semi join keys using(ts_code,dt) order by ts_code,dt,t"
        ).df()
        paths = {
            k: dict(zip(g.t, g.itertuples())) for k, g in q.groupby(["ts_code", "dt"])
        }
        print(x.groupby(["height", "bucket"]).size(), x.fourth.min(), x.fourth.max())
    rows = []
    for r in keys.itertuples():
        b = paths.get((r.ts_code, r.dt), {})
        for t in [31, 32, 33, 35]:
            if not all(m in b for m in range(31, t + 7)):
                continue
            p = b[t].close
            gain = p / r.pre_close - 1
            slope = gain - r.gap
            up = r.up_limit
            ratio = sum(b[i].amount for i in range(31, t + 1)) / r.prior_cash
            old = cap(p, up, 0.01)
            nxt = b[t + 1]
            for stress, pol in enumerate(COST):
                a = match(b, t + 1, 100, old, True, pol)[0] > 0 and p < up
                same = sweep(b, t, 100, old, up, pol)[0] > 0
                new = sweep(b, t, 100, cap(p, up), up, pol)[0] > 0
                eligible = p < up and slope > 0
                high = max(b[i].high for i in range(31, t + 1))
                clean = eligible and high < up
                bar = b[t + 1 + pol.delay]
                raw = clean and bar.high < up and bar.close > p
                high_only = (
                    raw
                    and round(bar.high * 100) > old
                    and bar.vol * pol.participation >= 100
                    and bar.vol > 0
                    and bar.amount / bar.vol <= old / 100 + 1e-9
                    and bar.low - 0.005 <= bar.amount / bar.vol <= bar.high + 0.005
                )
                rows.append(
                    dict(
                        ts_code=r.ts_code,
                        dt=r.dt,
                        height=r.height,
                        t=t,
                        stress=stress,
                        gain=gain,
                        slope=slope,
                        ratio=ratio,
                        eligible=eligible,
                        clean=clean,
                        rising=raw,
                        high_only=high_only,
                        old=eligible and a,
                        sweep=eligible and new,
                        rescued=clean and not a and same,
                        miss=clean and not a and new,
                        locked=eligible and nxt.close >= up,
                    )
                )
    df = pd.DataFrame(rows)
    save(df, "profile_detail")
    out = []
    for (h, t, s), g in df.groupby(["height", "t", "stress"]):
        d = dict(height=h, t=t, stress=s, n=len(g))
        for k in ["gain", "slope", "ratio"]:
            for n in [25, 50, 75]:
                d[k + str(n)] = g[k].quantile(n / 100)
        for (
            k
        ) in "eligible clean rising high_only old sweep rescued miss locked".split():
            d[k] = g[k].sum()
        out.append(d)
    panel = pd.DataFrame(out)
    save(panel, "profile")
    print(panel[panel.stress == 0].round(4).to_string(index=False))
    # Predefined only from training anatomy: most upward unsealed examples still
    # buyable for one lot after delay; prefer the earlier minute in a tie.
    count = panel[panel.stress == 1].groupby("t").sweep.sum()
    print(count)
    (ROOT / "clock.txt").write_text(str(count.idxmax()))


if __name__ == "__main__":
    profile()
