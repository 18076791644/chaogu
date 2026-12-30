"""Unauthenticated Eastmoney pages, isolated by query date range. No research loaders."""

import json, time, sys
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from dh.live.free_daily import fetch_top_inst, fetch_top_list

URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
REPORTS = {
    "board": (
        "RPT_DAILYBILLBOARD_DETAILSNEW",
        "TRADE_DATE",
        "SECURITY_CODE,EXPLANATION",
    ),
    "block": ("RPT_DATA_BLOCKTRADE", "TRADE_DATE", "SECURITY_CODE,DAILY_RANK"),
    "reduce": ("RPT_SHARE_HOLDER_INCREASE", "NOTICE_DATE", "SECURITY_CODE,HOLDER_NAME"),
    "unlock": ("RPT_LIFT_STAGE", "FREE_DATE", "SECURITY_CODE"),
    "exec": ("RPT_EXECUTIVE_HOLD_DETAILS", "CHANGE_DATE", "SECURITY_CODE,GGEID"),
}


def page(name, start, end, i):
    code, col, secondary = REPORTS[name]
    params = dict(
        reportName=code,
        pageNumber=i,
        pageSize=1000,
        filter=f"({col}>='{start}')({col}<='{end}')",
        columns="ALL",
        sortColumns=col + "," + secondary,
        sortTypes=",".join(["1"] * (2 + secondary.count(","))),
        client="WEB",
        source="WEB",
    )
    for attempt in range(4):
        try:
            r = requests.get(URL, params=params, timeout=18)
            r.raise_for_status()
            data = r.json()
            if not data.get("success") or not data.get("result"):
                raise ValueError(str(data.get("message")))
            return data["result"]
        except (ValueError, requests.RequestException) as e:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def download(dest, name, start, end):
    folder = dest / name / (start + "_" + end)
    folder.mkdir(exist_ok=True, parents=True)

    def get(i):
        file = folder / f"{i}.json"
        if not file.exists():
            data = page(name, start, end, i)
            tmp = file.with_suffix(".part")
            tmp.write_text(
                json.dumps(
                    dict(at=datetime.now(timezone.utc).isoformat(), result=data),
                    ensure_ascii=False,
                ),
                encoding="utf8",
            )
            tmp.replace(file)
        return json.loads(file.read_text(encoding="utf8"))["result"]

    first = get(1)
    count, pages = int(first["count"]), int(first["pages"])
    rows = []
    print(name, count, pages, flush=True)
    for i in range(1, pages + 1):
        p = get(i)
        if (p["count"], p["pages"]) != (count, pages) or not p["data"]:
            raise ValueError("page changed or missing")
        rows.extend(p["data"])
    if len(rows) != count:
        raise ValueError("incomplete")
    x = pd.DataFrame(rows)
    col = REPORTS[name][1]
    if (
        not x[col].str[:10].between(start, end).all()
        or not x[col].is_monotonic_increasing
    ):
        raise ValueError("bad dates")
    if name == "reduce" and pages > 1:
        seams = {
            get(i)["data"][-1][col][:10]
            for i in range(1, pages)
            if get(i)["data"][-1][col] == get(i + 1)["data"][0][col]
        }

        # Refetch boundary dates in full, avoiding pagination ties among equal names.
        def repair(day):
            p = folder / (day + ".json")
            if not p.exists():
                r = page(name, day, day, 1)
                if r["pages"] != 1 or len(r["data"]) != r["count"]:
                    raise ValueError("ambiguous boundary")
                p.write_text(json.dumps(r), encoding="utf8")
            y = pd.DataFrame(json.loads(p.read_text())["data"])
            if not y[col].str[:10].eq(day).all():
                raise ValueError(day)
            return y

        with ThreadPoolExecutor(2) as workers:
            x = pd.concat(
                [x[~x[col].str[:10].isin(seams)], *workers.map(repair, sorted(seams))],
                ignore_index=True,
            )
        if len(x) != count:
            raise ValueError("incomplete seams")
    elif x.astype(str).duplicated().any():
        raise ValueError("duplicate rows across pages")
    x.to_parquet(folder / "rows.parquet", index=False)
    print(name, len(x), x[col].min(), x[col].max(), flush=True)
    return x


def boards(
    dest,
    dates=(
        "20261229",
        "20261225",
        "20261224",
        "20261223",
        "20250630",
        "20250701",
        "20260901",
    ),
):
    for date in dates:
        for name, func in [("list", fetch_top_list), ("inst", fetch_top_inst)]:
            file = dest / f"{name}{date}.parquet"
            try:
                if file.exists():
                    continue
                x = func(date)
                if x.empty:
                    raise ValueError("empty")
                print(name, date, len(x), flush=True)
                x.to_parquet(file, index=False)
            except Exception as e:
                raise RuntimeError(f"{name} unavailable {date}") from e


def collect(root, start, end):
    root.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        jobs = [
            pool.submit(download, root, k, start, end) for k in REPORTS if k != "board"
        ]
        for j in jobs:
            j.result()


def refresh(dest, prev):
    """Refresh rolling inputs, including disclosures published after their notice date."""
    day = pd.Timestamp(prev)
    start = (day - pd.Timedelta(days=20)).date().isoformat()
    end = day.date().isoformat()
    dest.mkdir(exist_ok=True, parents=True)
    boards(dest, [prev])
    return (
        pd.read_parquet(dest / f"list{prev}.parquet"),
        pd.read_parquet(dest / f"inst{prev}.parquet"),
        download(dest, "block", start, end),
        download(dest, "reduce", start, end),
    )


if __name__ == "__main__":
    dest = Path(sys.argv[1]) / "em"
    dest.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) == 2:
        with ThreadPoolExecutor(2) as pool:
            j = pool.submit(boards, dest)
            historic = pool.submit(download, dest, "board", "2024-07-01", "2026-12-25")
            collect(dest, "2025-06-01", "2026-12-25")
            j.result()
            historic.result()
    elif len(sys.argv) == 3:
        refresh(dest, sys.argv[2])
    else:
        start, end = sys.argv[2:]
        boards(dest, [end.replace("-", "")])
        collect(dest, start, end)
