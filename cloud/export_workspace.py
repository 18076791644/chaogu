"""PC only. Export the current historical workspace without secrets or raw tick archives."""

import sys, json, zipfile, duckdb, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "desktop"))
import terminal as t


def main():
    b = t.backend
    root = b.DERIVED_DIR
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    work = tempfile.TemporaryDirectory(dir=out)
    tmp = Path(work.name) / "part.parquet"
    d = b.pulse.current()
    c = duckdb.connect()
    c.execute("set threads=4")
    c.execute("set memory_limit='1GB'")
    with zipfile.ZipFile(
        out / "archive.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=2
    ) as z:
        for x in [
            *b.it.OUT.glob("*"),
            b.mr.PRED_PATH,
            b.it.risk.RISK_CHIPS,
            root / "pulse/audit.csv",
            root / "leader_v15/regime_29m.parquet",
            *d.glob("*"),
            d.parent / "current",
        ]:
            if x.is_file() and (
                x.suffix in (".csv", ".parquet", ".txt") or not x.suffix
            ):
                z.write(x, "derived/" + x.relative_to(root).as_posix())
        z.writestr("catalog.json", json.dumps(b.catalog()))
        for name in (
            "stock_basic",
            "trade_cal",
            "adj_factor",
            "moneyflow_dc",
            "limit_list_d",
        ):
            z.write(b.clean_file(name), "tables/" + name + ".parquet")
        for table in ("daily", "daily_basic", "moneyflow_ths", "index_daily"):
            cols = (
                "ts_code,trade_date,open,high,low,close"
                if table == "daily"
                else "max(trade_date) trade_date"
            )
            if table == "index_daily":
                cols = "trade_date,ts_code,close"
            cond = (
                "ts_code='000001.SH' and trade_date>='20240101'"
                if table == "index_daily"
                else "trade_date>='20250501'"
            )
            c.execute(
                f"copy (select {cols} from read_parquet('{b.clean_file(table).as_posix()}') where {cond}) to '{tmp.as_posix()}' (format parquet,compression zstd)"
            )
            z.write(tmp, "tables/" + table + ".parquet")
            tmp.unlink()
        c.execute(
            f"copy (select distinct dt from read_parquet('{b.it.leader_v13.AUCTION_FEAT.as_posix()}')) to '{tmp.as_posix()}' (format parquet)"
        )
        z.write(
            tmp, "derived/" + b.it.leader_v13.AUCTION_FEAT.relative_to(root).as_posix()
        )
        tmp.unlink()
    print("core", (out / "archive.zip").stat().st_size, flush=True)
    c.execute(
        f"create table wanted as select distinct dt,ts_code from read_parquet('{d.as_posix()}/rank*.parquet')"
    )
    with zipfile.ZipFile(out / "tape.zip", "w", zipfile.ZIP_STORED) as z:
        for dt in t.call({"cmd": "calendar"})["history"]:
            f = t.RAW / (dt + ".parquet")
            if not f.exists():
                continue
            c.execute(
                f"""copy (select ts_code,time,price,bid_px1,bid_vol1,ask_vol1,bid_vol2,ask_vol2 from read_parquet('{f.as_posix()}') where ts_code in (select ts_code from wanted where dt='{dt}') and time between 91500000 and 92506000 qualify row_number() over(partition by ts_code,time//100000,time%100000//15000 order by time desc)=1) to '{tmp.as_posix()}' (format parquet, compression zstd)"""
            )
            z.write(tmp, "l2/" + dt + ".parquet")
            tmp.unlink()
    print("tape", (out / "tape.zip").stat().st_size)
    work.cleanup()


if __name__ == "__main__":
    main()
