"""Precompute before the bell; never submit an order. Retail auction quotes are proxies."""

from datetime import datetime
from pathlib import Path
from time import perf_counter
import tempfile
from functools import lru_cache
import pandas as pd
import numpy as np
import lightgbm as lgb
from dh.live import monitor, quotes, auction_recorder
from dh.live.daily_signal import veto_reasons
from . import auction, panel, signals
from .auction import ROOT, connect, src


def prepare(dt):
    folder = ROOT / "forward" / monitor.date_key(dt)
    folder.mkdir(parents=True, exist_ok=True)
    with connect(4) as c:
        prev = monitor.previous(c, dt)
        panel.prior(c, dt, dt)
        x = c.execute(
            f"select h.*,s.name from hist h left join {src('stock_basic')} s using(ts_code)"
        ).df()
        if len(x) < 2000 or x.ts_code.duplicated().any() or not x.prev.eq(prev).all():
            raise ValueError("Prior market missing, incomplete or duplicated")
        x = x.merge(
            monitor.hazards(c, dt, prev), on="ts_code", how="left", validate="1:1"
        )
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp) / "prior.parquet"
        x.to_parquet(p, index=False)
        p.replace(folder / p.name)
    return x


def proxy(df, dt):
    """Only use recorded quotations with both exchange and reception stamps available."""
    ref = pd.to_datetime(
        df.quote_time.astype(str).str.replace(r"\D", "", regex=True),
        format="%Y%m%d%H%M%S",
        errors="coerce",
    )
    lag = (pd.to_datetime(df.fetched_at, errors="coerce") - ref).dt.total_seconds()
    mask = (
        lag.between(0, 20)
        & ref.dt.strftime("%Y%m%d").eq(dt)
        & ref.dt.strftime("%H%M%S").between("091500", "092506")
    )
    x = df[mask].copy()
    x["date"] = int(dt)
    x["time"] = ref[mask].dt.strftime("%H%M%S").astype(int) * 1000
    lots = np.where(x.source.eq("tencent"), 100, 1)
    for side in ("bid", "ask"):
        for n in (1, 2):
            x[f"{side}_vol{n}"] = x[f"{side}{n}_vol"] * lots
    x["price"] = x.open * 10000
    x["bid_px1"] = x.bid1 * 10000
    return x.sort_values("fetched_at").drop_duplicates(["ts_code", "time"])


def morning(c, dt):
    raw = auction.RAW / f"{dt}.parquet"
    if raw.exists():
        result = auction.extract(c, [raw])
        if not result.dt.eq(dt).all():
            raise ValueError("Archive mismatch")
        return result, "archive"
    files = list((auction_recorder.SNAP_DIR / dt).glob("*.parquet"))
    if files:
        columns = [
            "ts_code", "quote_time", "fetched_at", "source", "open", "bid1",
            "bid1_vol", "bid2_vol", "ask1_vol", "ask2_vol",
        ]
        df = proxy(
            pd.concat([pd.read_parquet(p, columns=columns) for p in sorted(files)], ignore_index=True), dt
        )
        if len(df):
            return auction.extract(c, df), "retail_proxy"
    return (
        pd.DataFrame(
            columns=signals.KEY
            + signals.AUCTION
            + ["v24", "bins", "tail_bins", "opening", "final_time"],
            dtype=float,
        ),
        "missing",
    )


@lru_cache(maxsize=2)
def models_for(dest, minute):
    models = {
        target: lgb.Booster(model_file=str(dest / f"live_{minute}_{target}.txt"))
        for target in signals.TARGETS
    }
    return models


def score(dest, prior, q, auc, minute):
    if minute not in (35, 40):
        raise ValueError("Unsupported minute")
    dt = prior.dt.iloc[0]
    if (
        not prior.dt.eq(dt).all()
        or not prior.prev.lt(dt).all()
        or prior.ts_code.duplicated().any()
    ):
        raise ValueError("Invalid prior panel")
    cutoff = (dest / f"cutoff_{minute}").read_text().strip()
    if monitor.date_key(cutoff) >= dt:
        raise ValueError("Use historical predictions for this date")
    z = prior.merge(q.rename(columns={"cash5": "cash"}), on="ts_code", validate="1:1")
    if len(z) < max(2000, len(prior) * 0.9):
        raise ValueError("Insufficient recent quotes")
    if auc.empty:
        for col in set(
            signals.AUCTION + ["v24", "bins", "tail_bins", "opening", "final_time"]
        ):
            z[col] = np.nan
    else:
        z = z.merge(auc, on=signals.KEY, how="left", validate="1:1")
    rows, mood = signals.screen(z, minute)
    if rows.empty:
        return rows, mood
    models = models_for(dest, minute)
    rows = signals.predict(rows, models).sort_values("rank")
    rows["trained_through"] = cutoff
    rows["quote_ok"] = (
        rows.ask1.gt(0) & rows.ask1.lt(rows.up_limit) & rows.ask1_vol.ge(1)
    )
    rows["warnings"] = [
        " / ".join(veto_reasons(r)) for r in rows.fillna(0).itertuples()
    ]
    rows["qty"] = 0
    return rows, mood


def capture(dest, *, prior_file=None):
    now = datetime.now(monitor.CN)
    dt = now.strftime("%Y%m%d")
    if now.strftime("%H%M") not in ("0935", "0940"):
        raise ValueError("Outside observation windows")
    folder = ROOT / "forward" / dt
    file = prior_file or folder / "prior.parquet"
    if prior_file is not None and not file.is_file():
        raise ValueError("Missing free prior")
    prior = pd.read_parquet(file) if file.exists() else prepare(dt)
    with connect(4) as c:
        auc, source = morning(c, dt)
    response = quotes.fetch_quotes(prior.ts_code)
    if response.get("failed") or any(r.get("source") != "tencent" for r in response["rows"]):
        raise ValueError("Incomplete or mixed quote batches")
    stamp = datetime.now(monitor.CN)
    if stamp.minute != now.minute or stamp.hour != 9 or stamp.date() != now.date():
        raise ValueError("Snapshot missed")
    q = monitor.fresh(response["rows"], stamp, stamp.minute)
    start = perf_counter()
    rows, mood = score(dest, prior, q, auc, stamp.minute)
    if prior_file is not None:
        rows["warnings"] = "免费观察 · 风控未核全"
        mood["free"] = True
    millis = 1000 * (perf_counter() - start)
    key = stamp.strftime("%H%M%S%f")
    mood["auction_source"] = source
    mood["build"] = dest.name
    mood["compute_ms"] = millis
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for kind, df in [("quotes", q), ("mood", mood), ("watch", rows)]:
            p = Path(tmp) / f"{key}_{kind}.parquet"
            df.to_parquet(p, index=False)
            p.replace(folder / p.name)
    return rows, mood
