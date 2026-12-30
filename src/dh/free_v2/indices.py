import sys, duckdb
from pathlib import Path


def index_data(out):
    import requests, json

    x = duckdb.sql(
        """select trade_date dt,right(ts_code,2) market,close from 'E:/tigerboard_data/clean/index_daily.parquet'
 where ts_code in ('000001.SH','399001.SZ') and trade_date between '20240101' and '20261225'"""
    ).df()

    for code in ("sh000001", "sz399001"):
        market = code[:2].upper()
        path = out / (code + ".json")
        if not path.exists():
            r = requests.get(
                "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
                params={"param": code + ",day,2026-12-21,2026-12-25,20,qfq"},
                timeout=15,
            )
            rows = r.json()["data"][code]["day"]
            path.write_text(json.dumps(rows))
        for row in json.loads(path.read_text()):
            day = row[0].replace("-", "")
            prior = x[(x.dt == day) & (x.market == market)]
            if len(prior):
                assert abs(prior.close.item() - float(row[2])) < 0.00501
            elif day in ("20261223", "20261224"):
                x.loc[len(x)] = [day, market, float(row[2])]
    return x


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = index_data(Path(sys.argv[2]))
    data.to_parquet(root / "indices.parquet", index=False)
    data.loc[data.market == "SH", ["dt", "close"]].sort_values("dt").to_parquet(
        root / "index.parquet", index=False
    )
