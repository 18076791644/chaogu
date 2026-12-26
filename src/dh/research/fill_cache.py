"""Recover the minute path only for the frozen entry lists; no auction feed."""

from dh.research.four_models import OUT as PREV
from dh.data.duck import connect, src
import pandas as pd

OUT = PREV.parent / "execution_v2"
RAW = OUT / "minutes.parquet"


def original(period, kind):
    root = PREV if period == "2026" else PREV / "2025H2"
    return pd.read_csv(
        root / f"combined_sealed_50000_{kind}.csv", dtype={"day": str, "entry": str}
    )


def build():
    OUT.mkdir(exist_ok=True)
    signals = pd.concat(
        [
            original(y, "orders").query("side=='buy'")[["code", "day"]]
            for y in ("2025H2", "2026")
        ]
    )
    extract(signals, RAW)


def extract(signals, raw):
    from hashlib import sha256

    stamp = raw.with_suffix(".sha256")
    key = sha256(signals.to_csv(index=False).encode()).hexdigest()
    if raw.exists() and stamp.exists() and stamp.read_text() == key:
        return
    with connect(4) as c:
        c.execute("set memory_limit='2200MB'")
        c.execute("set preserve_insertion_order=false")
        c.register("signals", signals)
        c.execute(
            f"""create temp table wanted as with cal as
        (select cal_date,row_number() over(order by cal_date) i from {src('trade_cal')}
        where exchange='SSE' and is_open=1)
        select distinct code ts_code,strftime(strptime(d.cal_date,'%Y%m%d'),'%Y-%m-%d') dt
        from signals join cal a on a.cal_date=signals.day join cal d on d.i>=a.i and d.i<=a.i+15"""
        )
        tmp = raw.with_suffix(".tmp")
        c.execute(
            f"""copy (select ts_code,replace(substr(trade_time,1,10),'-','') as day,
            cast(substr(trade_time,15,2) as int) as minute_no,open,high,low,close,vol,amount
            from {src('stk_mins')} m semi join wanted w on w.ts_code=m.ts_code and w.dt=substr(m.trade_time,1,10)
            where trade_time>='2025-02-05' and trade_time<'2026-12-26' and freq='1min'
            and substr(trade_time,12,5) between '09:31' and '09:41'
            order by ts_code,day,minute_no) to '{tmp.as_posix()}' (format parquet,compression zstd)"""
        )
        tmp.replace(raw)
        stamp.write_text(key)
        print(c.execute(f"select count(*) from '{raw.as_posix()}'").fetchall())


if __name__ == "__main__":
    build()
