"""Daily free-source snapshots. Never write inferred values into paid history."""

from datetime import datetime, timedelta

from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import requests
from state import HOME, put, alert
from dh.live import quotes


DIR = HOME / "free"
MODELS = HOME / "lite-models"


def read(name):
    return pd.read_parquet(HOME / "tables" / (name + ".parquet"))


def save(df, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=p.parent) as tmp:
        f = Path(tmp) / p.name
        df.to_parquet(f, index=False, compression="zstd")
        f.replace(p)


def calendar(dt):
    cal = read("trade_cal")
    ss = cal[cal.exchange == "SSE"].sort_values("cal_date").copy()
    last = ss.cal_date.max()
    target = (datetime.strptime(dt, "%Y%m%d") + timedelta(days=20)).strftime("%Y%m%d")
    while last < target:
        start = datetime.strptime(last, "%Y%m%d") + timedelta(days=1)
        r = requests.get(
            "https://www.szse.cn/api/report/exchange/onepersistenthour/monthList",
            params={"month": start.strftime("%Y-%m")},
            timeout=8,
        )
        r.raise_for_status()
        data = {v["jyrq"].replace("-", ""): int(v["jybz"]) for v in r.json()["data"]}
        prev = ss[ss.is_open == 1].cal_date.max()
        records = []
        d = start
        while d.month == start.month:
            k = d.strftime("%Y%m%d")
            if data[k] not in (0, 1):
                raise ValueError("Invalid calendar")
            records.append(["SZSE", k, data[k], prev])
            if data[k]:
                prev = k
            d += timedelta(days=1)
        if sum(v[2] for v in records) < 8:
            raise ValueError("Calendar incomplete")
        ss = pd.concat(
            [
                ss,
                pd.DataFrame(
                    records,
                    columns=["exchange", "cal_date", "is_open", "pretrade_date"],
                ),
            ]
        )
        last = ss.cal_date.max()
    save(ss, DIR / "calendar.parquet")
    return ss


def sessions():
    path = DIR / "calendar.parquet"
    x = (
        pd.read_parquet(path)
        if path.exists()
        else read("trade_cal").query("exchange=='SSE'")
    )
    return x


def previous(dt):
    row = sessions().loc[lambda c: c.cal_date.eq(dt)]
    if len(row) != 1:
        raise ValueError("No validated trading calendar")
    return row.pretrade_date.iloc[0], bool(row.is_open.iloc[0])


def codes():
    b = read("stock_basic")
    return sorted(
        b.loc[
            b.market.eq("主板") & b.ts_code.str.match(r"^(60\d{4}\.SH|00\d{4}\.SZ)$"),
            "ts_code",
        ].unique()
    )


def close_frame(rows, dt, size):
    df = pd.DataFrame(rows)
    t = df.quote_time.astype(str)
    x = df[
        t.str[:8].eq(dt) & t.str[8:].ge("150000") & df.volume.gt(0) & df.price.gt(0)
    ].copy()
    x["amount"] = x.amount_yuan.fillna(x.amount_wan * 10000) / 1000
    if (
        len(x) < max(2500, 0.90 * size)
        or x.ts_code.duplicated().any()
        or x[["name", "pct", "amount"]].isna().any().any()
    ):
        raise ValueError("Insufficient closing quotes")
    x["trade_date"] = dt
    x["st"] = x.name.str.upper().str.contains("ST|退")
    x["sealed"] = x.limit_up.gt(0) & x.price.sub(x.limit_up).abs().lt(0.005)
    if x.limit_up.gt(0).mean() < 0.95 or x.sealed.sum() < 1:
        raise ValueError("Limit price coverage")
    return x.rename(columns={"price": "close", "pct": "pct_chg"})


def universe(dt):
    prev, _ = previous(dt)
    p = DIR / (prev + ".parquet")
    if p.exists():
        return sorted(pd.read_parquet(p, columns=["ts_code"]).ts_code.unique())
    base = read("daily")
    return sorted(
        set(base[base.trade_date == base.trade_date.max()].ts_code) & set(codes())
    )


def closing(dt):
    names = codes()
    data = quotes.fetch_quotes(names, batch=100, workers=8)
    if data["failed"]:
        raise ValueError("Closing batch failed")
    frame = close_frame(data["rows"], dt, len(names))
    save(frame, DIR / (dt + ".parquet"))
    return len(frame)


def sync(dt, after):
    try:
        try:
            calendar(dt)
        except Exception:
            alert(dt + "calendar", "交易日历延展失败，使用已核验日期")
        prev, opened = previous(dt)
        target = dt if opened and after else prev
        if (
            target > read("daily").trade_date.max()
            and not (DIR / (target + ".parquet")).exists()
        ):
            closing(target)
        required = (
            sessions()
            .loc[lambda x: x.is_open.eq(1) & x.cal_date.le(target), "cal_date"]
            .tail(40)
        )
        last = read("daily").trade_date.max()
        missing = [
            d for d in required if d > last and not (DIR / (d + ".parquet")).exists()
        ]
        if missing:
            raise ValueError("Gap " + missing[0])
        put(
            "sync",
            dict(
                ok=True,
                date=dt,
                through=target,
                status="免费观察 · 风控不完整",
                free=True,
            ),
        )
        return True
    except Exception as exc:
        put(
            "sync",
            dict(
                ok=False,
                free=True,
                date=dt,
                table="日线或交易日历",
                status=type(exc).__name__,
            ),
        )
        return False


def prepare(dt):
    prev, opened = previous(dt)
    if not opened:
        raise ValueError("Closed")
    basic = read("stock_basic")
    d = read("daily")
    last = d.trade_date.max()
    u = read("limit_list_d")
    u = (
        u[u["limit"] == "U"]
        .groupby(["trade_date", "ts_code"], as_index=False)
        .limit_times.max()
    )
    cols = ["ts_code", "trade_date", "pct_chg", "amount", "sealed"]
    d = d[d.ts_code.isin(codes())].merge(u, how="left", on=["trade_date", "ts_code"])
    d["sealed"] = d.limit_times.gt(0)
    parts = [d[cols]]
    for date in (
        sessions()
        .loc[
            lambda a: a.is_open.eq(1) & a.cal_date.gt(last) & a.cal_date.le(prev),
            "cal_date",
        ]
        .tail(40)
    ):
        parts.append(pd.read_parquet(DIR / (date + ".parquet"), columns=cols))
    a = pd.concat(parts, ignore_index=True).sort_values(["ts_code", "trade_date"])
    a = a[a.trade_date.le(prev)].copy()
    if prev <= last:
        st = read("stock_st")
        ignore = st.loc[st.trade_date.eq(prev), "ts_code"]
    else:
        snap = pd.read_parquet(DIR / (prev + ".parquet"))
        ignore = snap.loc[snap.st, "ts_code"]
        basic = basic[~basic.ts_code.isin(snap.ts_code)]
        basic = pd.concat([basic, snap[["ts_code", "name"]]])
    a["turnover"] = a.amount * 1000
    group = a.groupby("ts_code")
    a["streak"] = a.groupby(["ts_code", (~a.sealed).cumsum()]).sealed.cumsum()
    for key, col, n, op in [
        ("boards", "sealed", 20, "sum"),
        ("height", "streak", 20, "max"),
        ("avg20", "turnover", 20, "mean"),
    ]:
        a[key] = getattr(group[col].rolling(n), op)().droplevel(0)
    import numpy as np

    a["logret"] = np.log1p(a.pct_chg / 100)
    for n in [5, 15]:
        a["chg" + str(n)] = np.expm1(group.logret.rolling(n).sum().droplevel(0))
    x = a[a.trade_date.eq(prev) & a.avg20.gt(0) & ~a.ts_code.isin(ignore)].merge(
        basic[["ts_code", "name"]], on="ts_code", validate="1:1"
    )
    if len(x) < 2500:
        raise ValueError("Prior too small")
    x = x.rename(columns={"trade_date": "prev", "pct_chg": "pct"}).assign(
        dt=dt, theme=None, heat=np.nan, flow=np.nan
    )
    # Strictly separate the lite prior from the production feature cache.
    save(x, DIR / "prior" / (dt + ".parquet"))
    return x
