"""Append-only SW level two snapshots via the public Sina industry feed."""

import time, json, sys, math, os, uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
import pandas as pd

URL = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center."


def today():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d")


def get(op, **params):
    for n in range(4):
        try:
            r = requests.get(URL + op, params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except (ValueError, requests.RequestException):
            if n == 3:
                raise
            time.sleep(2**n)


def single(root, name, node):
    p = root / (node + ".json")
    if p.exists():
        return json.loads(p.read_text(encoding="utf8"))
    count = int(get("getHQNodeStockCount", node=node))
    result = []
    for i in range(1, math.ceil(count / 80) + 1):
        rows = get("getHQNodeData", node=node, page=i, num=80, sort="symbol", asc=1)
        if not rows:
            raise ValueError(node)
        result.extend(r["symbol"] for r in rows)
    if len(set(result)) != count or len(result) != count:
        raise ValueError((node, count, len(result)))
    temp = p.with_suffix("." + uuid.uuid4().hex)
    temp.write_text(json.dumps(result), encoding="utf8")
    temp.replace(p)
    return result


def collect(root):
    day = today()
    path = root / "pulls" / day
    path.mkdir(parents=True, exist_ok=True)
    groups = next(g[1] for g in get("getHQNodes")[1][0][1] if g[0] == "申万二级")
    if len(groups) < 100 or len(set(g[2] for g in groups)) != len(groups):
        raise ValueError("invalid sector list")

    def work(g):
        name, _, node = g[:3]
        if not node.startswith("sw2_"):
            raise ValueError(node)
        rows = single(path, name, node)
        print(node, len(rows), flush=True)
        return [
            (s[2:] + "." + s[:2].upper(), name, node)
            for s in rows
            if s.startswith(("sh60", "sz00"))
        ]

    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(work, g) for g in groups]
        x = pd.DataFrame(
            [r for job in jobs for r in job.result()],
            columns=["ts_code", "sector", "node"],
        )
    if today() != day:
        raise ValueError("mixed sessions")
    x.to_csv(path / "candidate.csv", index=False)
    return x, day


def publish(root, x, old, day=None):
    if x.ts_code.duplicated().any() or x.sector.isna().any():
        raise ValueError("ambiguous classification")
    old = old.dropna(subset=["sector"])
    z = old[["ts_code", "sector"]].merge(
        x, on="ts_code", how="outer", suffixes=("_old", ""), validate="1:1"
    )
    common = z.dropna(subset=["sector_old", "sector"])
    same = common.sector.eq(common.sector_old).sum()
    print("overlap", len(common), len(old), len(x), "agree", same)
    if (
        len(old) < 2500
        or len(common) < 0.97 * max(len(old), len(x))
        or same < 0.97 * len(common)
    ):
        raise ValueError("snapshot quarantined")
    # Retain prior classification for temporarily absent symbols.
    retained = old[~old.ts_code.isin(x.ts_code)].copy()
    retained["retained"] = True
    x = x.assign(retained=False)
    return append(root, pd.concat([x, retained], ignore_index=True), day)


def append(root, x, day=None):
    path = root / "verified"
    path.mkdir(exist_ok=True, parents=True)
    day = day or today()
    if day != today():
        raise ValueError("no backdating")
    dst = path / (day + ".parquet")
    tmp = path / (uuid.uuid4().hex + ".tmp")
    x.to_parquet(tmp, index=False)
    try:
        if today() != day:
            raise ValueError("mixed dates")
        os.link(tmp, dst)
    finally:
        tmp.unlink()
    return dst


def snapshot(root, prev):
    candidates = sorted(
        p for p in (root / "verified").glob("????????.parquet") if p.stem <= prev
    )
    if not candidates:
        raise LookupError("no known map for that date")
    p = candidates[-1]
    return p.stem, pd.read_parquet(p)


def historical(members, prev):
    u = members[
        (members.in_date <= prev)
        & (members.out_date.isna() | (members.out_date > prev))
    ]
    return (
        u.sort_values(["in_date", "l2_code"], ascending=[False, True])
        .drop_duplicates("ts_code")[["ts_code", "l2_name"]]
        .rename(columns={"l2_name": "sector"})
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    saved = root / "verified" / (today() + ".parquet")
    if saved.exists():
        print(saved)
        sys.exit(0)
    x, day = collect(root)
    try:
        _, old = snapshot(root, day)
    except LookupError:
        old = pd.read_parquet(sys.argv[2])
    print(publish(root, x, old, day))
