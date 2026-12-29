"""Refresh a sliding market window. The scheduler won't prepare on a failed sync."""

from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from state import HOME, put, now
from seed import FIELDS
from provider import DataAPIMCPClient
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

TABLES = HOME / "tables"
LIMITS = dict(
    daily=6000,
    adj_factor=6000,
    limit_list_d=6000,
    stock_basic=6000,
    ths_hot=2000,
    kpl_concept_cons=3000,
    moneyflow_dc=8000,
    share_float=10000,
    stk_holdertrade=3000,
)


def read(name):
    return pd.read_parquet(TABLES / (name + ".parquet"))


def unpack(raw):
    if isinstance(raw, list):
        return pd.DataFrame(raw), False
    if (
        not isinstance(raw, dict)
        or raw.get("error")
        or raw.get("code", 0) not in (0, "0", 200)
    ):
        raise ValueError("response")
    for key in ("items", "records", "rows", "data"):
        if key in raw:
            data = raw[key]
            if isinstance(data, dict):
                return unpack(data)
            if isinstance(data, list):
                return pd.DataFrame(data, columns=raw.get("fields") or None), bool(
                    raw.get("has_more")
                )
    raise ValueError("response shape")


def fetch(client, name, **params):
    limit = LIMITS.get(name, 1000)
    batches = []
    for offset in range(0, 100000, limit):
        frame, more = unpack(
            client.call_api(
                name, params, fields=FIELDS[name].split(), limit=limit, offset=offset
            )
        )
        if frame.empty and more:
            raise ValueError("empty page")
        if len(frame):
            frame = frame[FIELDS[name].split()]
            if batches and frame.equals(batches[-1]):
                raise ValueError("repeated page")
            batches.append(frame)
        if not more and len(frame) < limit:
            break
    else:
        raise ValueError("page limit")
    return (
        pd.concat(batches, ignore_index=True)
        if batches
        else pd.DataFrame(columns=FIELDS[name].split())
    )


def previous(cal, dt):
    a = cal.loc[(cal.exchange == "SSE") & (cal.cal_date == dt)]
    if len(a) != 1:
        raise ValueError("calendar missing")
    return str(a.iloc[0].pretrade_date), int(a.iloc[0].is_open) == 1


def shift(dt, n):
    return (datetime.strptime(dt, "%Y%m%d") + timedelta(days=n)).strftime("%Y%m%d")


def stage(folder, name, frame):
    schema = pq.read_schema(TABLES / (name + ".parquet")).remove_metadata()
    tab = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    pq.write_table(tab, folder / (name + ".parquet"), compression="zstd")


def sync(dt, closing=False, client=None, deadline=None):
    name = "DataAPI"
    try:
        put("sync", dict(ok=False, date=dt, table=name, status="更新中"))
        if client is None:
            client = DataAPIMCPClient(max_retries=2, timeout=15)
            client.initialize()
        with TemporaryDirectory(dir=HOME) as tmp:
            folder = Path(tmp)
            name = "trade_cal"
            cal = fetch(
                client,
                name,
                exchange="SSE",
                start_date=shift(dt, -180),
                end_date=shift(dt, 90),
            )
            prev, opened = previous(cal, dt)
            target = dt if closing and opened else prev
            stage(folder, name, cal)
            old = read("daily").trade_date.max()
            if old > target or old < shift(target, -30):
                raise ValueError("reseed")
            dates = sorted(
                cal.loc[
                    cal.is_open.eq(1) & cal.cal_date.between(old, target), "cal_date"
                ]
            )
            if not dates or dates[-1] != target:
                raise ValueError("bad calendar")
            for name, fields in FIELDS.items():
                if deadline and now() >= deadline:
                    raise TimeoutError()
                if name == "trade_cal":
                    continue
                put("sync", dict(ok=False, date=dt, table=name, status="更新中"))
                key = (
                    "trade_date"
                    if "trade_date" in fields.split()
                    else "ann_date" if "ann_date" in fields.split() else None
                )
                if key:
                    base = read(name)
                    lo = shift(target, -125)
                    keep = base["float_date" if name == "share_float" else key].ge(
                        lo
                    ) & base[key].lt(old)
                    chunks = [base[keep]]
                    days = (
                        dates
                        if key == "trade_date"
                        else pd.date_range(old, target).strftime("%Y%m%d")
                    )
                    for d in days:
                        if deadline and now() >= deadline:
                            raise TimeoutError()
                        x = fetch(client, name, **{key: d})
                        if len(x) and not x[key].eq(d).all():
                            raise ValueError("date mismatch")
                        if name in ("daily", "adj_factor", "moneyflow_dc"):
                            if x.ts_code.duplicated().any() or len(x) < 4000:
                                raise ValueError("incomplete")
                        if (
                            name
                            in (
                                "ths_hot",
                                "stock_st",
                                "kpl_concept_cons",
                                "limit_list_d",
                            )
                            and x.empty
                        ):
                            raise ValueError("empty")
                        if len(x):
                            chunks.append(x)
                    result = pd.concat(chunks, ignore_index=True)
                else:
                    result = fetch(client, name)
                    if result.empty or (
                        name == "stock_basic"
                        and (len(result) < 4000 or result.ts_code.duplicated().any())
                    ):
                        raise ValueError("incomplete")
                stage(folder, name, result)
            # Publish daily last so interrupted refreshes replay the same date range.
            for p in sorted(folder.glob("*.parquet"), key=lambda p: p.stem == "daily"):
                p.replace(TABLES / p.name)
        put(
            "sync",
            dict(
                ok=True,
                free=False,
                date=dt,
                through=target,
                at=now().isoformat(),
                status="更新完成",
            ),
        )
        return True
    except Exception as exc:
        reason = "令牌过期" if "40101" in str(exc) else type(exc).__name__
        put("sync", dict(ok=False, date=dt, table=name, status=reason))
        return False
