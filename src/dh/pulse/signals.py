"""Same scoring path for reconstructed and forward observations."""

import numpy as np
import pandas as pd
import lightgbm as lgb
from . import panel
from .auction import ROOT, connect

TRACKS = ["ice", "crowd", "relay", "returning"]
AUCTION = ["lift", "rush", "expansion", "fade", "imbalance", "matched_ratio"]
BASE = [
    "pct",
    "streak",
    "boards",
    "height",
    "chg5",
    "chg15",
    "flow",
    "heat",
    "gain",
    "gap",
    "bounce",
    "relative",
    "activity",
    "liquidity",
    "premium",
    "advance",
    "strength",
    "mood",
    "breadth",
]
KEY = ["dt", "ts_code"]


def screen(raw, minute):
    if raw.duplicated(KEY).any() or not raw.prev.lt(raw.dt).all():
        raise ValueError("Invalid panel cutoff or duplicate quote")
    x = raw.copy()
    x["minute"] = minute
    x["gain"] = x.px / x.pre_close - 1
    x["gap"] = x.open / x.pre_close - 1
    x["bounce"] = x.gain - x.gap
    x["activity"] = x.cash / x.avg20
    x["liquidity"] = np.log1p(x.cash)
    x["matched_ratio"] = x.v24 * x.open / x.avg20
    x["quality"] = (
        x.bins.ge(12)
        & x.tail_bins.ge(2)
        & x.opening.sub(x.open).abs().le(0.005)
        & x.final_time.between(92500000, 92506000)
        & x[AUCTION].notna().all(axis=1)
    )
    x.loc[~x.quality, AUCTION] = np.nan
    all_days = x.groupby("dt")
    mood = all_days.agg(
        universe=("gain", "size"),
        breadth=("gain", lambda r: r.gt(0).mean()),
        median=("gain", "median"),
        yesterday=("pct", "median"),
        coverage=("quality", "mean"),
    )
    leaders = x[x.streak.gt(0)]
    mood = mood.join(
        leaders.groupby("dt").agg(
            premium=("gain", "median"),
            advance=("gain", lambda r: r.gt(0.02).mean()),
            prior_count=("gain", "size"),
            opening_premium=("gap", "median"),
        )
    )
    mood["strength"] = x.gain.gt(0.05).groupby(x.dt).mean()
    mood["mood"] = 100 * (
        0.35 * mood.advance
        + 0.3 * (0.5 + 10 * mood.premium).clip(0, 1)
        + 0.2 * mood.breadth
        + 0.15 * (mood.strength * 50).clip(0, 1)
    )
    mood["minute"] = minute
    x = x.join(mood.drop(columns="minute"), on="dt")
    groups = x.groupby(["dt", "theme"])
    size = groups.gain.transform("size")
    x["peer"] = (groups.gain.transform("sum") - x.gain) / (size - 1).where(size.ge(5))
    x["peer_edge"] = x.gain - x.peer
    x["relative"] = x.gain - x["median"]
    x = x[
        x.cash.ge(5e6)
        & x.gain.between(0.005, 0.089)
        & (x.px < x.up_limit - 0.005)
        & x.activity.gt(0.015)
        & x.universe.ge(2000)
        & x.prior_count.ge(5)
    ].copy()
    x["ice"] = (
        (x.yesterday.lt(-0.7) | x.opening_premium.lt(-0.01))
        & x.pct.lt(-3)
        & x.gap.gt(-0.02)
        & x.relative.gt(0.01)
    )
    x["crowd"] = (
        x.breadth.lt(0.5)
        & x.relative.ge(0.025)
        & (x.boards.gt(0) | x.heat.gt(0))
        & x.chg5.gt(0)
    )
    x["relay"] = x.mood.ge(40) & (
        x.streak.gt(0) | ((x.gain.ge(0.02)) & x.bounce.gt(0.012) & x.activity.gt(0.10))
    )
    x["returning"] = (
        x.streak.eq(0) & x.boards.ge(1) & x.chg15.gt(0) & x.pct.lt(0) & x.bounce.gt(0)
    )
    x = x[x[TRACKS].any(axis=1)].copy()
    x["tracks"] = (
        x[TRACKS].apply(lambda row: ",".join(row.index[row]), axis=1) if len(x) else ""
    )
    return x.sort_values(KEY), mood.reset_index()


TARGETS = ["seal", "promote", "multi", "net", "fill_lot", "broken", "premium_next"]


def fit(train, features):
    settings = dict(
        n_estimators=55,
        num_leaves=9,
        min_child_samples=70,
        learning_rate=0.07,
        reg_lambda=8,
        n_jobs=3,
        random_state=41,
        verbosity=-1,
    )
    models = {}
    for target in TARGETS:
        model = (
            lgb.LGBMRegressor(**settings)
            if target == "net"
            else lgb.LGBMClassifier(**settings)
        )
        columns = features + (
            ["peer", "peer_edge"]
            if target in ("broken", "fill_lot", "premium_next")
            else []
        )
        sample = train[train.next_px.notna()] if target == "premium_next" else train
        models[target] = model.fit(sample[columns], sample[target]).booster_
    return models


def predict(x, models):
    x = x.copy()
    if x.empty:
        return x
    for target, model in models.items():
        x["est_" + target] = model.predict(x[model.feature_name()], num_threads=3)
    x["score"] = (
        0.45 * x.est_net + 0.05 * x.est_seal + 0.10 * x.est_promote + 0.20 * x.est_multi
    )
    x["rank"] = x.groupby("dt").score.rank(ascending=False, method="first")
    return x


def outcomes(x, y):
    x = x.merge(y, on=KEY, validate="1:1")
    x["seal"] = x.board.ge(1).astype(int)
    x["promote"] = (x.board.ge(1) & x.next_board.ge(2)).astype(int)
    x["multi"] = (x.promote.eq(1) & x.third_board.ge(3)).astype(int)
    x["premium_next"] = x.next_px.gt(x.px * 1.004).astype(int)
    x["net"] = (x.exit_px / x.px - 1 - 0.004).clip(-0.2, 0.25)
    return x


def walk(x, minute, dest, use_auction=True):
    cols = BASE + (AUCTION if use_auction else [])
    result = []
    for _, test in x[x.dt.ge("20250701")].groupby(
        pd.to_datetime(x.dt).dt.to_period("Q")
    ):
        train = x[x.maturity.lt(test.dt.min()) & x.net.notna()]
        if train.dt.nunique() < 50:
            raise ValueError("Insufficient training history")
        obs = predict(test, fit(train, cols))
        obs["trained_through"] = train.maturity.max()
        result.append(obs)
    if use_auction:
        history = x[x.maturity.notna() & x.net.notna()]
        for target, model in fit(history, cols).items():
            model.save_model(str(dest / f"live_{minute}_{target}.txt"))
        (dest / f"cutoff_{minute}").write_text(history.maturity.max())
    return pd.concat(result)


def build(dest):
    start, end = "20250205", "20261225"
    with connect(4) as c:
        panel.prior(c, start, end)
        y = panel.labels(c)
        for minute in (35, 40):
            selected = []
            daily = []
            for lo, hi in [(start, "20251231"), ("20260101", end)]:
                raw = panel.historic(c, lo, hi, minute)
                x, m = screen(raw, minute)
                selected.append(x)
                daily.append(m)
                del raw
            x = outcomes(pd.concat(selected), y)
            x = x.merge(panel.fill_labels(c, x, minute), on=KEY, validate="1:1")
            pd.concat(daily).to_parquet(dest / f"mood{minute}.parquet", index=False)
            for enabled in [True, False] if minute == 35 else [True]:
                result = walk(x, minute, dest, enabled)
                tag = str(minute) if enabled else "no_l2"
                result.to_parquet(dest / f"rank{tag}.parquet", index=False)
                print(
                    tag,
                    len(result),
                    result.dt.nunique(),
                    result.quality.mean(),
                    flush=True,
                )


def shortlist(rows, track=None, style="balanced", limit=1):
    x = rows if track is None else rows[rows[track]]
    # Feature-only choices. Never replace a failed fill with a later-ranked stock.
    if style == "early":
        x = x[x.gain.between(0.02, 0.04)]
    if style == "execution":
        x = x[
            x.est_net.gt(0)
            & x.est_fill_lot.ge(0.6)
            & x.est_premium_next.ge(0.5)
            & x.peer_edge.gt(0)
        ]
        value = (
            x.est_net + 0.08 * x.est_promote - 0.03 * x.est_broken
        ) * x.est_fill_lot
    elif style == "reversal":
        x = x[x.ice | x.returning]
        value = x.rush.clip(-0.05, 0.05) + x.relative + 0.02 * x.heat + x.est_net
    elif style == "pursuit":
        value = x.score
    else:
        x = x[x.est_net.gt(0)]
        value = x.est_net + x.est_promote * 0.08 + x.est_multi * 0.12
    return (
        x.assign(priority=value)
        .sort_values(["dt", "priority", "ts_code"], ascending=[True, False, True])
        .groupby("dt")
        .head(limit)
    )


def impulse(x, threshold=0.01, ignore_l2=False):
    """Scarce rebound candidates. No fitted labels or stock-specific exceptions."""
    mask = (
        (x.ice | x.returning)
        & x.relative.gt(0)
        & x.gain.le(0.05)
        & x.cash.ge(3e7)
        & x.boards.ge(1)
    )
    if not ignore_l2:
        mask &= x.quality & x.rush.ge(threshold) & x.expansion.gt(0) & x.lift.gt(0)
    return (
        x[mask]
        .assign(priority=lambda z: z.liquidity + z.relative * 10 + z.heat)
        .sort_values(["dt", "priority", "ts_code"], ascending=[True, False, True])
    )


def recovery(rows, shock=-2.0, use_l2=True):
    """Broad selloff followed by positive median marked-to-market returns on prior leaders."""
    x = impulse(rows, ignore_l2=not use_l2)
    x = x[x.ice & x.yesterday.le(shock) & x.premium.gt(0)]
    return x.drop_duplicates("dt")
