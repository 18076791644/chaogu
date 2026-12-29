"""Cross-sectional watch lists. Scores are percentiles, never probabilities."""

import json
import logging
import time
import pandas as pd
from state import get, put, now
import free_mode as lite
from dh.pulse import forward
from dh.live import quotes


def build(prior, quotes_df, stamp, auction=None, replay=False):
    dt = stamp.strftime("%Y%m%d")
    if not prior.dt.eq(dt).all() or not prior.prev.lt(dt).all() or len(prior) < 2500:
        raise ValueError("Invalid prior")
    opening = auction is not None
    q = quotes_df.copy()
    t = pd.to_datetime(q.quote_time.astype(str), format="%Y%m%d%H%M%S", errors="coerce")
    age = (stamp.replace(tzinfo=None) - t).dt.total_seconds()
    if not t.dt.strftime("%Y%m%d").eq(dt).all() and replay:
        raise ValueError("Replay date mismatch")
    if not replay:
        valid = age.between(0, 90) & t.dt.strftime("%Y%m%d").eq(dt)
        clock = t.dt.strftime("%H%M%S")
        valid &= (
            clock.between("092500", "092559")
            if opening
            else (clock.between("093000", "113000") | clock.between("130000", "150000"))
        )
        q = q.loc[valid].copy()
    q = q[
        q.prev_close.gt(0)
        & q.open.gt(0)
        & ~q.name.str.upper().str.contains("ST|退", na=True)
    ]
    q["px"] = q.open if opening else q.price
    q = q[q.px.gt(0) & q.limit_up.gt(0)]
    x = prior[["ts_code", "avg20", "streak", "boards", "chg5"]].merge(
        q, on="ts_code", validate="1:1"
    )
    x = x[x.avg20.gt(0)].copy()
    if len(x) < 0.9 * len(prior):
        raise ValueError("Incomplete quotes")
    x["gain"] = x.px / x.prev_close - 1
    x["locked"] = x.px.ge(x.limit_up - 0.005)
    if opening:
        x = x.merge(auction[auction.dt.eq(dt)], on="ts_code", validate="1:1")
        x = (
            x[
                x.bins.ge(12)
                & x.tail_bins.ge(2)
                & x.final_time.between(92500000, 92506000)
                & x.opening.sub(x.open).abs().le(0.005)
            ]
            .dropna(subset=["v24", "rush", "lift", "expansion", "imbalance", "fade"])
            .copy()
        )
        x["activity"] = x.v24 * x.open / x.avg20
        features = {
            "activity": 25,
            "rush": 20,
            "imbalance": 15,
            "expansion": 15,
            "lift": 10,
            "streak": 10,
            "fade": -5,
        }
    else:
        x["activity"] = x.amount_yuan.fillna(x.amount_wan * 10000) / x.avg20
        x["drive"] = x.px / x.open - 1
        x = x[x.high.ge(x.px)].copy()
        x["hold"] = x.px / x.high - 1
        features = {
            "activity": 30,
            "drive": 20,
            "hold": 15,
            "gain": 15,
            "streak": 10,
            "chg5": 10,
        }
    x = x[x.activity.gt(0)].dropna(subset=list(features)).copy()
    count = len(x)
    if count < (0.5 if opening else 0.9) * len(prior):
        raise ValueError("Incomplete factors")
    x["score"] = sum(
        abs(w) * (x[k] if w > 0 else -x[k]).rank(pct=True) for k, w in features.items()
    )
    x = (
        x[x.gain.gt(0)]
        .sort_values(["score", "ts_code"], ascending=[False, True])
        .head(30)
        .copy()
    )
    x["rank"] = range(1, len(x) + 1)
    cols = [
        "ts_code",
        "name",
        "px",
        "gain",
        "streak",
        "score",
        "rank",
        "locked",
        "activity",
        "quote_time",
    ] + (
        ["rush", "imbalance", "expansion", "fade", "lift"]
        if opening
        else ["drive", "hold", "chg5"]
    )
    return dict(
        date=dt,
        slot="0925" if opening else "live",
        at=stamp.isoformat(),
        replay=replay,
        count=count,
        total=len(prior),
        rows=json.loads(x[cols].to_json(orient="records", double_precision=6)),
    )


def snapshot(dt, opening):
    is_lite = get("sync", {}).get("free", True)
    path = (lite.DIR / "prior" / (dt + ".parquet") if is_lite
            else forward.ROOT / "forward" / dt / "prior.parquet")
    prior = pd.read_parquet(path)
    auc = None
    if opening:
        with forward.connect(2) as c:
            auc, source = forward.morning(c, dt)
        if source != "retail_proxy":
            raise ValueError("No real-time auction")
    data = quotes.fetch_quotes(prior.ts_code.tolist(), batch=100, workers=8, timeout=4)
    stamp = now()
    if stamp.strftime("%Y%m%d") != dt or (opening and stamp.strftime("%H%M") != "0925"):
        raise ValueError("Expired snapshot")
    result = build(prior, pd.DataFrame(data["rows"]), stamp, auc)
    put(result["slot"], result)


def rolling():
    while True:
        try:
            stamp = now()
            dt = stamp.strftime("%Y%m%d")
            h = stamp.strftime("%H%M%S")
            if "093005" <= h <= "113000" or "130005" <= h <= "150000":
                sync = get("sync", {})
                if sync.get("free"):
                    prev, opened = lite.previous(dt)
                else:
                    from update import previous, read
                    prev, opened = previous(read("trade_cal"), dt)
                if (
                    opened
                    and sync.get("ok")
                    and get("prepared_kind") == ("lite" if sync.get("free") else "full")
                    and sync.get("through") == prev
                    and get("prepared") == dt
                ):
                    snapshot(dt, False)
        except Exception:
            logging.exception("rolling rank")
        time.sleep(30 if "093000" <= h <= "150000" else 4)
