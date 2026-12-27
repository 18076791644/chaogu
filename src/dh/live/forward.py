"""Immutable forward observation summaries and independent close marks (not fills)."""

from dh.data.duck import connect, src, DERIVED_DIR
from dh.live.monitor import date_key
import pandas as pd


def assess(dt):
    date_key(dt)
    paths = sorted((DERIVED_DIR / "forward" / dt).glob("*_watch.parquet"))
    return mark_paths(dt, paths)


def mark_paths(dt, paths):
    if not paths:
        return dict(date=dt, state="not_recorded", rows=[])
    x = pd.read_parquet(paths[0])
    if x.empty:
        return dict(date=dt, state="empty", rows=[])
    with connect(4) as c:
        dates = [
            r[0]
            for r in c.execute(
                f"""select cal_date from {src("trade_cal")} where exchange='SSE'
        and is_open=1 and cal_date>=? order by 1 limit 6""",
                [dt],
            ).fetchall()
        ]
        if not dates or dates[0] != dt:
            raise ValueError("Missing session calendar")
        c.register("observations", x[["ts_code"]])
        bars = c.execute(
            f"""select d.ts_code,d.trade_date,d.close,a.adj_factor from {src("daily")} d
        join {src("adj_factor")} a using(trade_date,ts_code) semi join observations using(ts_code)
        where d.trade_date between ? and ?""",
            [dt, dates[-1]],
        ).df()
    marks = bars.assign(value=bars.close * bars.adj_factor).pivot(
        index="ts_code", columns="trade_date", values="value"
    )
    fields = [
        "ts_code",
        "name",
        "px",
        "composite",
        "warnings",
        "risk_notes",
        "market_ok",
        "quote_ok",
        "risk_known",
        "auction_ok",
        "complete",
    ]
    result = x[[k for k in fields + ["score", "quality", "tracks"] if k in x]].copy()
    factor = bars[bars.trade_date.eq(dt)].set_index("ts_code").adj_factor
    result["rank"] = range(1, len(result) + 1)
    for i in (1, 3, 5):
        key = f"close_return_{i}"
        result[key] = None
        if len(dates) > i and dates[i] in marks:
            result[key] = (
                result.ts_code.map(marks[dates[i]])
                / (result.px * result.ts_code.map(factor))
                - 1
            )
    from json import loads

    return dict(
        date=dt,
        state="marked" if result.close_return_5.notna().all() else "partial",
        snapshot=paths[0].stem,
        rows=loads(result.to_json(orient="records", force_ascii=False)),
    )
