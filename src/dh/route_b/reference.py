"""Validation only. AKShare's public Eastmoney web convention, never a predictor."""

import ast, json, sys, zipfile
from pathlib import Path
import requests, pandas as pd


def sample(out):
    root = out / "reference"
    root.mkdir(exist_ok=True)
    for code in [
        "000001",
        "000002",
        "000063",
        "000333",
        "000651",
        "600000",
        "600036",
        "600519",
        "601318",
        "601398",
    ]:
        f = root / (code + ".json")
        if f.exists():
            continue
        try:
            x = requests.get(
                "https://push2his.eastmoney.com/api/qt/stock/kline/get",
                params=dict(
                    secid=str(int(code.startswith("6"))) + "." + code,
                    fields1="f1,f2,f3,f4,f5,f6",
                    fields2="f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                    klt=101,
                    fqt=1,
                    end="20261225",
                    lmt=210,
                ),
                timeout=5,
            ).json()["data"]["klines"]
            f.write_text(json.dumps(x))
            print(code, len(x), flush=True)
        except Exception as e:
            print(code, type(e).__name__, flush=True)


def compare(out):
    sys.path.insert(0, str(out / "deps"))
    import py_mini_racer

    with zipfile.ZipFile(out / "akshare-1.21.2-py3-none-any.whl") as z:
        tree = ast.parse(z.read("akshare/stock/flow/stock_cyq_em.py").decode())
    js = next(
        n.value.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "html_str"
    )
    vm = py_mini_racer.MiniRacer()
    vm.eval(js)
    rows = []
    for f in (out / "reference").glob("*.json"):
        data = pd.DataFrame(
            [s.split(",") for s in json.loads(f.read_text())],
            columns="date open close high low volume volume_money zf zdf zde hsl".split(),
        )
        for k in data.columns[1:]:
            data[k] = pd.to_numeric(data[k])
        data["index"] = range(len(data))
        records = data.to_dict("records")
        for i in range(len(records) - 20, len(records)):
            p = vm.call("CYQCalculator", i, records)
            lo, hi = p["percentChips"]["70"]["priceRange"]
            rows.append(
                dict(
                    ts_code=f.stem + (".SH" if f.stem.startswith("6") else ".SZ"),
                    dt=records[i]["date"].replace("-", ""),
                    win=p["benefitPart"],
                    conc=(float(hi) - float(lo)) / float(p["avgCost"]),
                )
            )
    if not rows:
        raise ValueError("no overlap")
    x = (
        pd.DataFrame(rows)
        .merge(pd.read_parquet(out / "chips.parquet"), on=["ts_code", "dt"])
        .dropna()
    )
    x.to_csv(out / "reference.csv", index=False)
    print(
        len(x),
        x.dt.min(),
        x.dt.max(),
        x[["win", "conc", "free_winner_rate", "free_chip_conc"]].corr("spearman"),
    )


if __name__ == "__main__":
    p = Path(sys.argv[1])
    sample(p)
    compare(p)
