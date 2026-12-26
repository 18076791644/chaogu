# -*- coding: utf-8 -*-
"""免费日增量同步：收盘后把当日 daily / limit_list_d / top_list / top_inst 补进本地。

用法：
    python src/dh/live/daily_sync.py                              # 自动选最近交易日
    python src/dh/live/daily_sync.py --date 20261225              # 指定日期同步
    python src/dh/live/daily_sync.py --date 20261225 --reconcile  # 与 E 盘 Tushare 数据对账

落盘：data/incremental/parquet/<table>/<YYYYMM>/<date>.parquet
日志：data/incremental/logs/sync.log
心跳：data/incremental/heartbeat.json
对账：data/incremental/reconcile_<date>.json
"""
from __future__ import annotations

import argparse
import json
import tempfile
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd  # noqa: E402

from dh.data.duck import INC_DIR, INCREMENTAL, connect, history as src  # noqa: E402
from dh.live import free_daily as fd  # noqa: E402

PARQ_DIR = INC_DIR / "parquet"
LOG_DIR = INC_DIR / "logs"
HEARTBEAT = INC_DIR / "heartbeat.json"

TABLES = INCREMENTAL


def log(msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line)
    with open(LOG_DIR / "sync.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def latest_trade_date() -> str:
    """最近一个已收盘的交易日（今天若是交易日但未到 15:30，用前一个交易日）。"""
    con = connect()
    today = datetime.now().strftime("%Y%m%d")
    now = datetime.now()
    last = con.execute(f"select max(cal_date) from {src('trade_cal')} where exchange='SSE'").fetchone()[0]
    if not last or last < today:
        raise RuntimeError(f"交易日历只到 {last}，请更新后同步，避免覆盖旧数据")
    d = con.execute(
        f"select max(cal_date) from {src('trade_cal')} where exchange='SSE' and is_open=1 and cal_date <= ?",
        [today],
    ).fetchone()[0]
    if d == today and (now.hour, now.minute) < (15, 30):
        d = con.execute(
            f"select max(cal_date) from {src('trade_cal')} where exchange='SSE' and is_open=1 and cal_date < ?",
            [today],
        ).fetchone()[0]
    return d


def publish(df: pd.DataFrame, table: str, date: str) -> Path:
    if df.empty or not df["trade_date"].astype(str).eq(date).all() or df["ts_code"].isna().any():
        raise ValueError(f"{table} 返回空表、日期不符或缺少代码")
    if table in ("daily", "limit_list_d") and df.duplicated(["ts_code", "trade_date"]).any():
        raise ValueError("股票日键重复")
    if table == "daily":
        if not df["close"].gt(0).all():
            raise ValueError("日线收盘价异常")
        with connect() as con:
            base = src('daily')
            count = con.execute(f"""select count(*) from {base}
                where trade_date=(select max(trade_date) from {base} where trade_date<=?)""",
                [date]).fetchone()[0]
        if count and len(df) < count * 0.95:
            raise ValueError(f"日线仅 {len(df)} 条，历史参考 {count}，暂不发布")
    out = PARQ_DIR / table / date[:6] / f"{date}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "pending.tmp"
        df.to_parquet(stage, index=False)
        stage.replace(out)
    return out


def refresh(date):
    """只在新增交易日完成双表同步后刷新派生数据。"""
    from dh.data.duck import DERIVED_DIR, src as merged
    with connect() as c:
        if c.execute(f"select max(trade_date) from {src('daily')}").fetchone()[0] >= date:
            return "historical"
        missing = c.execute(f"""
            with dates as (select cal_date d from {src('trade_cal')} where exchange='SSE'
              and is_open=1 and cal_date > (select max(trade_date) from {src('daily')})
              and cal_date<=?)
            select d from dates where d not in (select distinct trade_date from {merged('daily')})
               or d not in (select distinct trade_date from {merged('limit_list_d')})
        """,[date]).fetchall()
        if missing:
            raise RuntimeError(f"日线或涨跌停池缺少交易日 {missing[:5]}")
    # SQL templates bind source paths at import time.
    from dh.data.limit_events import build_limit_events
    from dh.regime.engine import build_regime
    DERIVED_DIR.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DERIVED_DIR) as tmp:
        for name,build in [('limit_events',build_limit_events),('regime_daily',build_regime)]:
            df=build(save=False)
            if date not in set(df.trade_date):
                raise RuntimeError(f"{name} 未覆盖 {date}")
            df.to_parquet(Path(tmp)/f"{name}.parquet",index=False,compression="zstd")
        for path in Path(tmp).glob("*.parquet"):
            path.replace(DERIVED_DIR/path.name)
    return "updated"


def sync(date: str, tables: tuple[str, ...] = TABLES) -> dict:
    summary: dict = {"date": date, "tables": {}, "started_at": datetime.now().isoformat(timespec="seconds")}
    for t in tables:
        t0 = time.time()
        try:
            df = fd.FETCHERS[t](date)
            out = publish(df, t, date)
            rec = {"rows": int(len(df)), "seconds": round(time.time() - t0, 1), "path": str(out)}
            summary["tables"][t] = rec
            log(f"[sync] {date} {t}: rows={rec['rows']} ({rec['seconds']}s)")
        except Exception as exc:  # noqa: BLE001
            summary["tables"][t] = {"error": str(exc)[:300]}
            log(f"[sync] {date} {t} ERROR: {exc}")
    summary["ok"] = bool(tables) and all("error" not in r for r in summary["tables"].values())
    INC_DIR.mkdir(parents=True, exist_ok=True)
    if all(k in summary["tables"] and "error" not in summary["tables"][k]
           for k in ("daily", "limit_list_d")):
        try:
            summary["derived"] = refresh(date)
        except Exception as exc:
            summary["ok"] = False
            summary["derived_error"] = str(exc)[:300]
            log(f"[refresh] {date} ERROR: {exc}")
    summary["done_at"] = datetime.now().isoformat(timespec="seconds")
    HEARTBEAT.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def _load_inc(table: str, date: str) -> pd.DataFrame | None:
    p = PARQ_DIR / table / date[:6] / f"{date}.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p)


def _diff_report(ts: pd.DataFrame, inc: pd.DataFrame, key: list[str], cols: list[str],
                 tols: dict[str, float] | None = None) -> dict:
    """按 key 对齐两边，报告缺漏与字段差异。"""
    tols = tols or {}
    a = ts.set_index(key)
    b = inc.set_index(key)
    idx_a, idx_b = set(a.index), set(b.index)
    common = idx_a & idx_b
    out = {
        "n_ts": len(a), "n_inc": len(b), "n_common": len(common),
        "missing_in_inc": len(idx_a - idx_b), "extra_in_inc": len(idx_b - idx_a),
        "fields": {},
    }
    if idx_a - idx_b:
        out["missing_sample"] = [list(x) if isinstance(x, tuple) else x for x in list(idx_a - idx_b)[:10]]
    if idx_b - idx_a:
        out["extra_sample"] = [list(x) if isinstance(x, tuple) else x for x in list(idx_b - idx_a)[:10]]
    cols = [c for c in cols if c in a.columns and c in b.columns]
    if common and cols:
        aa = a.loc[list(common), cols]
        bb = b.loc[list(common), cols]
        for c in cols:
            if pd.api.types.is_numeric_dtype(aa[c]) and pd.api.types.is_numeric_dtype(bb[c]):
                d = (aa[c].astype(float) - bb[c].astype(float)).abs()
                tol = tols.get(c, 0.01)
                bad = int((d > tol).sum())
                out["fields"][c] = {
                    "bad": bad,
                    "mean_abs_diff": round(float(d.mean()), 4) if len(d) else None,
                    "max_abs_diff": round(float(d.max()), 4) if len(d) else None,
                }
            else:
                sa = aa[c].fillna("").astype(str)
                sb = bb[c].fillna("").astype(str)
                bad = int((sa != sb).sum())
                out["fields"][c] = {"bad": bad}
    return out


def reconcile(date: str) -> dict:
    """与 E 盘 Tushare 表逐项对账。"""
    con = connect()
    res: dict = {"date": date}

    # daily
    ts = con.execute(f"select * from {src('daily')} where trade_date = ?", [date]).fetch_df()
    inc = _load_inc("daily", date)
    if inc is not None:
        res["daily"] = _diff_report(
            ts, inc, ["ts_code"],
            ["open", "high", "low", "close", "pre_close", "change", "pct_chg", "vol", "amount"],
            {"open": 0.011, "high": 0.011, "low": 0.011, "close": 0.011, "pre_close": 0.011,
             "change": 0.011, "pct_chg": 0.06, "vol": 1.0, "amount": 1.0},
        )

    # limit_list_d
    ts = con.execute(f"select * from {src('limit_list_d')} where trade_date = ?", [date]).fetch_df()
    inc = _load_inc("limit_list_d", date)
    if inc is not None:
        res["limit_list_d"] = _diff_report(
            ts, inc, ["ts_code", "limit"],
            ["close", "pct_chg", "amount", "float_mv", "total_mv", "turnover_ratio", "fd_amount",
             "first_time", "last_time", "open_times", "limit_times", "up_stat", "industry"],
            {"close": 0.011, "pct_chg": 0.06, "amount": 2.0, "float_mv": 2.0, "total_mv": 2.0,
             "turnover_ratio": 0.05, "fd_amount": 2.0},
        )

    # top_list（同一只股票可能有多条上榜原因，key 要带 reason）
    ts = con.execute(f"select * from {src('top_list')} where trade_date = ?", [date]).fetch_df()
    inc = _load_inc("top_list", date)
    if inc is not None:
        res["top_list"] = _diff_report(
            ts, inc, ["ts_code", "reason"],
            ["close", "pct_change", "turnover_rate", "amount", "l_sell", "l_buy", "l_amount",
             "net_amount", "net_rate", "amount_rate", "float_values"],
            {"close": 0.011, "pct_change": 0.06, "turnover_rate": 0.05, "amount": 2.0,
             "l_sell": 2.0, "l_buy": 2.0, "l_amount": 2.0, "net_amount": 2.0,
             "net_rate": 0.05, "amount_rate": 0.05, "float_values": 2.0},
        )

    # top_inst（同一席位可能有多行，按 key 汇总后再比）
    ts = con.execute(f"select * from {src('top_inst')} where trade_date = ?", [date]).fetch_df()
    inc = _load_inc("top_inst", date)
    if inc is not None:
        key = ["ts_code", "exalter", "side", "reason"]
        cols = ["buy", "buy_rate", "sell", "sell_rate", "net_buy"]
        a = ts.groupby(key, as_index=False)[cols].sum()
        b = inc.groupby(key, as_index=False)[cols].sum()
        res["top_inst"] = _diff_report(
            a, b, key, cols,
            {"buy": 2.0, "sell": 2.0, "net_buy": 2.0, "buy_rate": 0.05, "sell_rate": 0.05},
        )
        res["top_inst"]["n_rows_ts"] = int(len(ts))
        res["top_inst"]["n_rows_inc"] = int(len(inc))

    INC_DIR.mkdir(parents=True, exist_ok=True)
    out = INC_DIR / f"reconcile_{date}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="免费日增量同步（收盘后）")
    ap.add_argument("--date", default=None, help="YYYYMMDD，默认最近已收盘交易日")
    ap.add_argument("--tables", default=",".join(TABLES))
    ap.add_argument("--reconcile", action="store_true", help="只做对账（不重新抓取）")
    args = ap.parse_args(argv)
    date = args.date or latest_trade_date()
    if not date or len(date) != 8 or not date.isdigit():
        ap.error("日期必须为 YYYYMMDD")
    if args.reconcile:
        r = reconcile(date)
        print(json.dumps(r, ensure_ascii=True, indent=1, default=str))
        return 0
    tables = tuple(t.strip() for t in args.tables.split(",") if t.strip())
    if not tables or set(tables)-set(TABLES):
        ap.error("未知表名")
    with connect() as c:
        if not c.execute(f"select 1 from {src('trade_cal')} where exchange='SSE' and is_open=1 and cal_date=?", [date]).fetchone():
            ap.error("交易日历未覆盖该日期或非交易日")
    if 'daily' in tables and (date != datetime.now().strftime('%Y%m%d') or datetime.now().strftime('%H%M') < '1530'):
        log("日线快照仅支持交易日当天15:30后，跳过历史日期以防覆盖")
        return 1 if args.date else 0
    s = sync(date, tables)
    print(json.dumps(s, ensure_ascii=True, indent=1, default=str))
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
