"""Point-in-time inputs for both stored and streaming cross sections."""

import numpy as np
import pandas as pd

HEADS = ("net", "seal", "loss", "triple")


def features(x):
    if x.duplicated(["trade_date", "ts_code"]).any():
        raise ValueError("duplicate instrument")
    ok = x[["price", "open", "prev_close", "limit_up", "p935"]].gt(0).all(axis=1)
    a = x.loc[ok]
    g = a.price / a.prev_close - 1
    f = pd.DataFrame(
        dict(
            gain=g,
            gap=a.open / a.prev_close - 1,
            drive=a.price / a.open - 1,
            early=a.p935 / a.open - 1,
            follow=a.price / a.p935 - 1,
            log_price=np.log(a.price),
            room=a.limit_up / a.price - 1,
        )
    )
    f["breadth"] = g.gt(0).groupby(a.trade_date).transform("mean")
    f["heat"] = g.ge(0.07).groupby(a.trade_date).transform("mean")
    f["strength"] = f.drive.groupby(a.trade_date).rank(pct=True)
    return f[
        a.st.eq(False)
        & a.price.lt(a.limit_up - 0.005)
        & g.between(0.02, 0.098)
        & f.drive.gt(0)
    ]


def score(x, models):
    f = features(x)
    z = x.loc[f.index, ["ts_code", "trade_date"]].copy()
    for head in HEADS:
        z[head] = models[head].predict(f) if len(f) else np.nan
    z["score"] = z.net + 0.01 * z.seal + 0.05 * z.triple - 0.02 * z.loss
    return z.sort_values(
        ["trade_date", "score", "ts_code"], ascending=[True, False, True]
    )


def select(z, threshold=0.008):
    return z[z.score.ge(threshold)].groupby("trade_date").head(2)


def fit(f, y, threads=1):
    from lightgbm import LGBMRegressor

    models = {}
    for h in HEADS:
        m = LGBMRegressor(
            n_estimators=45,
            num_leaves=9,
            min_child_samples=180,
            learning_rate=0.06,
            n_jobs=threads,
            random_state=17,
            verbosity=-1,
            objective="regression" if h == "net" else "binary",
        )
        m.fit(f, y[h].astype(float))
        models[h] = m.booster_
    return models
