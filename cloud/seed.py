"""Export only live inputs from the training host into a fresh directory."""

from state import HOME
from dh.data.duck import connect, src
from dh.pulse.service import current
from dh.pulse.signals import TARGETS
from shutil import copyfile
from datetime import datetime, timedelta

FIELDS = {
    "trade_cal": "exchange cal_date is_open pretrade_date",
    "stock_basic": "ts_code name market",
    "daily": "ts_code trade_date close pct_chg amount",
    "adj_factor": "ts_code trade_date adj_factor",
    "limit_list_d": "ts_code trade_date limit limit_times",
    "stock_st": "ts_code trade_date",
    "ths_hot": "ts_code trade_date rank_time rank",
    "moneyflow_dc": "ts_code trade_date net_amount_rate",
    "kpl_concept_cons": "ts_code trade_date con_code name hot_num",
    "stk_alert": "ts_code start_date end_date",
    "stk_high_shock": "ts_code trade_date",
    "share_float": "ts_code ann_date float_date float_ratio",
    "stk_holdertrade": "ts_code ann_date in_de",
    "block_trade": "ts_code trade_date price",
}


def export():
    release = current()
    dest = HOME / "derived/pulse" / release.name
    dest.mkdir(parents=True, exist_ok=False)
    tables = HOME / "tables"
    tables.mkdir()
    with connect(2) as c:
        dt = c.execute("select max(trade_date) from " + src("daily")).fetchall()[0][0]
        lo = (datetime.strptime(dt, "%Y%m%d") - timedelta(days=125)).strftime("%Y%m%d")
        for name, fields in FIELDS.items():
            cols = ",".join('"' + i + '"' for i in fields.split())
            key = next(
                (
                    i
                    for i in ("trade_date", "float_date", "ann_date")
                    if i in fields.split()
                ),
                None,
            )
            cond = f" where {key}>='{lo}'" if key else ""
            c.execute(f"select {cols} from {src(name)}" + cond).df().to_parquet(
                str(tables / (name + ".parquet")), compression="zstd"
            )
    for m in [35, 40]:
        for f in [f"cutoff_{m}"] + [f"live_{m}_{i}.txt" for i in TARGETS]:
            copyfile(release / f, dest / f)
    (dest.parent / "current").write_text(dest.name)
    print(
        "export",
        dt,
        release.name,
        sum(i.stat().st_size for i in HOME.rglob("*") if i.is_file()),
    )


if __name__ == "__main__":
    export()
