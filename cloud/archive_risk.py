"""Archive the free event feeds with their retrieval timestamp."""

from datetime import datetime, timedelta, timezone
import time
import requests
import pandas as pd


def risk(day, out, report):
    end = datetime.strptime(day, "%Y%m%d").date()
    start = end - timedelta(days=6)
    report["risk"] = {}
    for name, code, col, sort in [
        ("block", "RPT_DATA_BLOCKTRADE", "TRADE_DATE", "SECURITY_CODE,DAILY_RANK"),
        (
            "reduce",
            "RPT_SHARE_HOLDER_INCREASE",
            "NOTICE_DATE",
            "SECURITY_CODE,HOLDER_NAME",
        ),
    ]:
        try:
            items = []
            count = None
            for i in range(1, 51):
                params = dict(
                    reportName=code,
                    pageNumber=i,
                    pageSize=1000,
                    filter=f"({col}>='{start}')({col}<='{end}')",
                    columns="ALL",
                    sortColumns=col + "," + sort,
                    sortTypes="1,1,1",
                    client="WEB",
                    source="WEB",
                )
                for attempt in range(3):
                    try:
                        r = requests.get(
                            "https://datacenter-web.eastmoney.com/api/data/v1/get",
                            params=params,
                            timeout=12,
                        )
                        r.raise_for_status()
                        data = r.json()["result"]
                        if not data:
                            raise ValueError("empty")
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2**attempt)
                if count is None:
                    count = data["count"]
                if count != data["count"]:
                    raise ValueError("page drift")
                items.extend(data["data"])
                if i >= data["pages"]:
                    break
            frame = pd.DataFrame(items)
            if (
                len(frame) != count
                or not frame[col].str[:10].between(str(start), str(end)).all()
            ):
                raise ValueError("coverage")
            frame["retrieved_utc"] = datetime.now(timezone.utc).isoformat()
            frame.to_parquet(out / (name + ".parquet"), index=False, compression="zstd")
            report["risk"][name] = count
        except Exception as e:
            report["risk"][name] = type(e).__name__
