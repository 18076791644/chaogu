"""Frozen pure V8 transforms without research I/O."""

import pandas as pd
import numpy as np


def from_snapshot(x):
    x = x.copy()
    # Same-day industry ranks stop at 09:35. Prior-day trend uses only completed bars.
    x["cashrank"] = x.cash5.groupby(x.dt).rank(pct=True)
    x["strong"] = x.gain.gt(0.02)
    x["large"] = x.cashrank.gt(0.97)
    sec = (
        x.groupby(["dt", "sector"])
        .agg(
            money=("cash5", "sum"),
            active=("large", "sum"),
            boards=("sealed", "sum"),
            rise=("gain", "mean"),
            leaders=("strong", "mean"),
            n=("gain", "size"),
        )
        .reset_index()
    )
    sec = sec[sec.n >= 8].copy()
    sec["heat"] = (
        sec.groupby("dt")[["money", "active", "boards", "rise", "leaders"]]
        .rank(pct=True)
        .mean(axis=1)
    )
    sec["heat"] = sec.heat.groupby(sec.dt).rank(pct=True)
    x = x.merge(sec[["dt", "sector", "heat"]], on=["dt", "sector"], validate="m:1")
    x["distance"] = x.px / x.ma10 - 1
    x["momentum"] = x.change10.groupby(x.dt).rank(pct=True)
    x["size"] = x.circ_mv.groupby(x.dt).rank(pct=True)
    x["bounce"] = x.gain - x.gap
    x["relative"] = x.gain - x.groupby(["dt", "sector"]).gain.transform("mean")
    x["leader"] = x[["heat", "cashrank", "momentum", "size"]].mean(axis=1)
    return x[
        (~x.sealed)
        & (x.cash5 >= 5e6)
        & (x.px > x.ma20)
        & (x.ma10 > x.ma20)
        & (x.change10 > 0)
    ].copy()


def select(x, style="retest", heat=0.8, bounce=0.01, band=0.025):
    mask = x.heat.ge(heat) & x.gain.between(-0.03, 0.04)
    if style == "retest":
        mask &= x.distance.abs().le(band) & (x.nup >= 1) & (x.pct_chg < 0)
    elif style == "core":
        mask &= (x.size >= 0.7) & x.distance.abs().le(band) & (x.bounce > 0)
    elif style == "dip":
        mask &= (
            x.gap.lt(-0.01) & (x.cashrank > 0.7) & (x.bounce > 0) & (x.change5 < 0.08)
        )
    elif style == "surge":
        mask &= x.trend & (x.bounce >= bounce) & (x.change5 < 0.08) & (x.relative > 0)
    else:
        raise ValueError(style)
    return (
        x.loc[mask]
        .sort_values(["dt", "leader", "ts_code"], ascending=[True, False, True])
        .drop_duplicates("dt")
    )


def trend_flags(x):
    dif = x.ewm(span=12, adjust=False).mean() - x.ewm(span=26, adjust=False).mean()
    ma20 = x.rolling(20).mean()
    ma60 = x.rolling(60).mean()
    flags = pd.DataFrame(
        dict(
            macd=dif > dif.ewm(span=9, adjust=False).mean(),
            bull=(x > ma20) & (ma20 > ma60),
            rising=(x > ma60) & (ma60 > ma60.shift(5)),
            momentum=(x.pct_change(20) > 0) & (x.pct_change(60) > 0),
        )
    )
    flags["confirm"] = flags.bull & flags.macd
    return flags
