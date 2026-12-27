"""Versioned UTF-8 subprocess interface for a local PC client. No network listener."""

import argparse
import re
from contextlib import redirect_stdout
from datetime import datetime
import json
import os
from dh.research.context import SIGNALS, INDICES
import sys
import pandas as pd
from dh.data.duck import DERIVED_DIR, PARQUET_DIR, clean_file, src, connect
from dh.live import monitor, forward
from dh.research import integrated as it, monster_ranker as mr, leader_v16, multisource
from dh.live.daily_signal import veto_reasons

from dh.pulse import service as pulse

VERSION = 1
MODES = pulse.MODES + (
    "quotes",
    "health",
    "catalog",
    "research",
    "session",
    "replay",
    "forward",
    "capture",
    "rebuild",
    "marks",
    "calendar",
)
FIELDS = [
    "dt",
    "ts_code",
    "prev",
    "sector",
    "px",
    "gain",
    "gap",
    "cash5",
    "heat",
    "leader",
    "score",
    "composite",
    "flow_score",
    "industry_score",
    "capital_score",
    "attention_score",
    "fundamental_score",
    "auction_score",
    "support_score",
    "confirmation",
    "complete",
    "auction_ok",
    "risk_known",
    "clean",
    "risk_notes",
    "warnings",
    "market_ok",
    "quote_ok",
    "quote_time",
    "ask1",
    "ask1_vol",
    "qty",
    "breadth_median",
    "training_end",
    "roe",
    "debt_to_assets",
    "n_cashflow_act",
    "total_revenue",
    "total_assets",
    "holder_num",
    "p_change_min",
    "p_change_max",
    "auc_ticks",
    "auc_imb_925",
    "auc_cancel_drop",
    "auc_lift",
    "auc_vol_growth",
    "name",
] + it.RISK


def records(x):
    return json.loads(x.to_json(orient="records", date_format="iso", force_ascii=False))


def catalog():
    groups = {
        "snapshot": "daily daily_basic adj_factor limit_list_d stock_st stock_basic index_daily trade_cal",
        "risk": "stk_alert stk_high_shock share_float stk_holdertrade block_trade",
        "context": "income_vip balancesheet_vip stk_holdernumber",
        "experimental": "fina_indicator_vip forecast_vip cashflow_vip",
        "multisource": " ".join(multisource.SOURCES)
        + " dc_member ths_member moneyflow_ind_dc moneyflow_ind_ths kpl_concept_cons",
        "replay": "stk_limit stk_mins",
    }
    roles = {t: k for k, v in groups.items() for t in v.split()}
    roles.update(
        {key: "breadth" if key in INDICES else "market_context" for key in SIGNALS}
    )
    names = {p.name for p in PARQUET_DIR.iterdir() if p.is_dir()} | set(roles)
    result = []
    for n in sorted(names):
        files = 0
        stamp = None
        for root, dirs, names_in_dir in os.walk(PARQUET_DIR / n):
            files += sum(f.endswith(".parquet") for f in names_in_dir)
            if names_in_dir:
                stamp = max(stamp or 0, os.stat(root).st_mtime)
        clean = clean_file(n)
        result.append(
            dict(
                table=n,
                role=roles.get(n, "unassigned"),
                parts=files,
                clean=clean.exists(),
                check_clean_age=bool(
                    clean.exists() and stamp and stamp > clean.stat().st_mtime
                ),
                available=bool(files or clean.exists()),
            )
        )
    return result


def health():
    now = datetime.now(monitor.CN)
    with connect(4) as c:
        latest = {
            t: c.execute(f"select max(trade_date) from {src(t)}").fetchone()[0]
            for t in (
                "daily",
                "adj_factor",
                "daily_basic",
                "moneyflow_dc",
                "moneyflow_ths",
                "index_daily",
                "limit_list_d",
            )
        }
        latest["calendar"] = c.execute(
            f"select max(cal_date) from {src('trade_cal')} where exchange='SSE'"
        ).fetchone()[0]
        today = now.strftime("%Y%m%d")
        session = c.execute(
            f"select is_open,pretrade_date from {src('trade_cal')} where exchange='SSE' and cal_date=?",
            [today],
        ).fetchone()
    for name, path in [
        ("l2", it.leader_v13.AUCTION_FEAT),
        ("risk", it.risk.RISK_CHIPS),
        ("research", it.OUT / "observe.parquet"),
        ("watch", mr.PRED_PATH),
    ]:
        latest[name] = (
            pd.read_parquet(path, columns=["dt"]).dt.max() if path.exists() else None
        )
    missing = [
        k
        for k in (
            "daily",
            "adj_factor",
            "daily_basic",
            "moneyflow_dc",
            "moneyflow_ths",
            "index_daily",
            "limit_list_d",
        )
        if session and session[0] and (not latest[k] or latest[k] < session[1])
    ]
    return dict(
        now=now.isoformat(),
        latest=latest,
        session=(
            "unknown" if not session else ("open_day" if session[0] else "closed_day")
        ),
        prior_missing=missing,
        execution="disabled",
        capture_window="09:35 Asia/Shanghai",
    )


def accounts():
    return pd.read_csv(it.OUT / "accounts.csv")


def replay(strategy, condition, dt):
    a = accounts()
    a = a[(a.strategy == strategy) & (a.condition == condition)]
    if len(a) != 1:
        raise ValueError("Unknown replay")
    prefix = strategy + "_" + condition
    nav = pd.read_csv(it.OUT / (prefix + "_nav.csv"), dtype={"day": str})
    orders = pd.read_csv(
        it.OUT / (prefix + "_orders.csv"), dtype={"day": str, "entry": str}
    )
    if dt:
        nav = nav[nav.day == dt]
        if nav.empty:
            raise ValueError("Outside replay")
        orders = orders[orders.day == dt]
    return dict(summary=records(a)[0], nav=records(nav), orders=records(orders))


def watch_rows(x):
    if x.empty:
        return []
    return records(x[[k for k in FIELDS if k in x]])


def session(dt):
    reg = leader_v16.load_regime_with_macd()
    if dt not in reg.index:
        raise ValueError("No cached regime for requested date")
    x = pd.read_parquet(it.OUT / "observe.parquet", filters=[("dt", "=", dt)])
    r = pd.read_parquet(mr.PRED_PATH, filters=[("dt", "=", dt)])
    if "buyable41" not in r:
        raise ValueError("Legacy ranking cache")
    r = r[r.rk <= 5].sort_values(["track", "rk"])
    risks = pd.read_parquet(it.risk.RISK_CHIPS, filters=[("dt", "=", dt)])
    r = r.merge(risks, on=it.KEY, how="left", validate="m:1")
    r["risk_notes"] = [" / ".join(veto_reasons(o)) for o in r.itertuples()]
    r = r[["track", "rk", "name", "ts_code", "px40", "gain40", "score", "risk_notes"]]
    with connect() as c:
        names = c.execute(f"select ts_code,name from {src('stock_basic')}").df()
    x = x.merge(names, on="ts_code", how="left", validate="m:1")
    x["composite"] = it.blended(x)
    x["risk_notes"] = [" / ".join(veto_reasons(o)) for o in x.itertuples()]
    ctx = pd.read_parquet(it.OUT / "market.parquet", filters=[("dt", "=", dt)])
    if ctx.empty:
        raise ValueError("Outside the historical market panel")
    return dict(
        context=records(ctx)[0],
        date=dt,
        mode="historical",
        market=records(reg.loc[[dt]])[0],
        morning=watch_rows(
            x.sort_values(["composite", "ts_code"], ascending=[False, True])
        ),
        watch=records(r),
        morning_state="observed" if len(x) else "no_records",
    )


def generation():
    if (it.OUT / "publishing").exists():
        raise RuntimeError("Research publication incomplete")
    marker = it.OUT / "published"
    return marker.stat().st_mtime_ns if marker.exists() else None


def live_quotes(codes):
    if (
        not isinstance(codes, list)
        or not 1 <= len(codes) <= 60
        or not all(
            isinstance(code, str)
            and re.fullmatch(r"(?:60[0-9]{4}\.SH|00[0-9]{4}\.SZ)", code)
            for code in codes
        )
    ):
        raise ValueError("Supply 1 to 60 main-board codes")
    data = monitor.quotes.fetch_quotes(list(dict.fromkeys(codes)))
    now = datetime.now(monitor.CN)
    result = []
    for row in data["rows"]:
        if row["ts_code"] not in codes:
            continue
        try:
            stamp = datetime.strptime(row["quote_time"], "%Y%m%d%H%M%S").replace(
                tzinfo=monitor.CN
            )
            age = (now - stamp).total_seconds()
        except (KeyError, ValueError, TypeError):
            age = None
        result.append(
            dict(
                row,
                age_seconds=age,
                fresh=age is not None and 0 <= age <= 20 and now.date() == stamp.date(),
            )
        )
    return dict(
        rows=result,
        missing=sorted(set(codes) - {r["ts_code"] for r in result}),
        failed=data["failed"],
    )


def dispatch(cmd, dt=None, strategy="filtered", condition="normal", codes=None):
    if cmd in pulse.MODES:
        return pulse.dispatch(cmd,dt,strategy,condition)
    if cmd == "quotes":
        if dt is not None:
            raise ValueError("Only current quotes supported")
        return live_quotes(codes)
    if cmd not in ("research", "session", "replay", "calendar"):
        return execute(cmd, dt, strategy, condition)
    before = generation()
    result = execute(cmd, dt, strategy, condition)
    if before != generation():
        raise RuntimeError("Research changed during read, retry")
    return result


def execute(cmd, dt, strategy, condition):
    if dt is not None:
        monitor.date_key(dt)
    if cmd == "marks":
        return forward.assess(dt)
    if cmd == "calendar":
        market = pd.read_parquet(it.OUT / "market.parquet", columns=["dt"]).dt
        recorded = sorted(
            p.name
            for p in (DERIVED_DIR / "forward").glob("????????")
            if p.is_dir() and any(p.glob("*_watch.parquet"))
        )
        return dict(history=sorted(market), recorded=recorded)
    if cmd == "health":
        return health()
    if cmd == "catalog":
        return catalog()
    if cmd == "rebuild":
        it.run()
        return records(accounts())
    if cmd == "research":
        return records(accounts())
    if cmd == "session":
        if not dt:
            raise ValueError("Explicit historical date required")
        return session(dt)
    if cmd == "replay":
        return replay(strategy, condition, dt)
    if cmd == "capture":
        if dt:
            raise ValueError("Capture uses current clock only")
        return dict(mode="watch_only", rows=watch_rows(monitor.capture()))
    if cmd == "forward":
        if not dt:
            raise ValueError("Explicit observation date required")
        paths = sorted((DERIVED_DIR / "forward" / dt).glob("*_watch.parquet"))
        return [
            dict(time=p.name.split("_")[0], rows=watch_rows(pd.read_parquet(p)))
            for p in paths
        ]
    raise ValueError("Unknown command")


def respond(request):
    result = dict(version=VERSION, command=None, ok=False, data=None, error=None)
    try:
        if isinstance(request, str):
            request = json.loads(request)
        if not isinstance(request, dict) or request.get("cmd") not in MODES:
            raise ValueError("Unknown request")
        result["command"] = request["cmd"]
        with redirect_stdout(sys.stderr):
            result["data"] = dispatch(**request)
        result["ok"] = True
        return json.dumps(result, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        result.update(
            ok=False, data=None, error=dict(type=type(exc).__name__, message=str(exc))
        )
        return json.dumps(result, ensure_ascii=False)


def main():
    sys.stdout.reconfigure(encoding="utf8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--date", dest="dt")
    ap.add_argument("--strategy", default="filtered")
    ap.add_argument("--condition", default="normal")
    ap.add_argument("--codes", nargs="+")
    args = ap.parse_args()
    if args.cmd == "stdio":
        sys.stdin.reconfigure(encoding="utf8")
        for line in sys.stdin:
            print(respond(line), flush=True)
        return 0
    response = respond(vars(args))
    print(response)
    return 0 if json.loads(response)["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
