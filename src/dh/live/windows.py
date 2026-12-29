"""Shared clock and price-only research signal. Never place an order."""
import pandas as pd

SLOTS = (955, 1005, 1430, 1445, 1450)


def phase(hhmm):
    for start, end, name in (
        (915, 930, "auction"), (930, 1006, "morning"), (1006, 1010, "wrap"),
        (1010, 1430, "quiet"), (1430, 1454, "late"), (1454, 1457, "wrap"),
        (1457, 1500, "closing"),
    ):
        if start <= hhmm < end:
            return name
    return "closed"


def rank(frame, band=(.02, .04)):
    x = frame[["ts_code", "price", "open", "prev_close", "limit_up", "st"]].copy()
    if x.ts_code.duplicated().any():
        raise ValueError("duplicate quote")
    x = x[x.st.eq(False) & x.open.gt(0) & x.prev_close.gt(0)
          & x.price.lt(x.limit_up - .005) & x.price.gt(x.open)]
    x["gain"] = (x.price / x.prev_close - 1).round(8)
    x["drive"] = (x.price / x.open - 1).round(8)
    return x[x.gain.between(*band)].sort_values(
        ["drive", "ts_code"], ascending=[False, True]
    )


def validated(rows, stamp, expected):
    df = pd.DataFrame(rows)
    if not expected or df.empty or set(df.source) != {"tencent"}:
        raise ValueError("source or coverage")
    t = pd.to_datetime(df.quote_time, format="%Y%m%d%H%M%S", errors="coerce")
    age = (stamp.replace(tzinfo=None) - t).dt.total_seconds()
    x = df[age.between(0, 45) & df.name.notna() & df.ts_code.isin(expected)
           & df.price.gt(0) & df.open.gt(0) & df.limit_up.gt(0) & df.prev_close.gt(0)].copy()
    if x.ts_code.nunique() < .95 * len(expected):
        raise ValueError("stale or incomplete")
    x["st"] = x.name.str.upper().str.contains("ST|退")
    if x.ts_code.duplicated().any():
        raise ValueError("duplicate quote")
    return x


def live(rows, stamp, expected):
    x = validated(rows, stamp, expected)
    z = rank(x).merge(x[["ts_code", "name", "quote_time"]], on="ts_code", validate="1:1")
    return dict(at=stamp.isoformat(), date=stamp.strftime("%Y%m%d"), count=len(x),
                total=len(expected), rows=z.to_dict("records"), source="tencent", version="price-1")
