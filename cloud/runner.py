"""Serial market worker. Run one instance, isolated from HTTP and push."""

import os, time, json, logging, threading
from datetime import datetime
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from state import configure, day, now, CN, put, get, alert

configure()
import pandas as pd
from dh.pulse import forward, service
from dh.live import auction_recorder as rec, quotes
from dh.live.universe import load_mainboard_universe
from update import sync, read, previous, shift
import free_mode as lite
import ranking

MODE = os.getenv("DRAGON_MODE", "unified")
if MODE not in {"unified", "free", "full"}:
    raise ValueError("Unknown DRAGON_MODE")
FREE = MODE == "free"


def limited():
    return FREE or (MODE == "unified" and get("sync", {}).get("free", True))


def prepared(dt):
    return get("prepared") == dt and get("prepared_kind") == ("lite" if limited() else "full")


def prepare_day(dt, prev):
    is_lite = limited()
    put("prepared", None)
    frame = lite.prepare(dt) if is_lite else forward.prepare(dt)
    if not frame.prev.eq(prev).all() or not frame.dt.eq(dt).all():
        raise ValueError("Wrong prior session")
    put("prepared_kind", "lite" if is_lite else "full")
    put("prepared", dt)



def session(dt):
    return lite.previous(dt) if limited() else previous(read("trade_cal"), dt)


def refresh(dt, closing):
    if FREE:
        return lite.sync(dt, closing)
    if MODE == "full" or os.environ.get("DATAAPI_TOKEN", "").strip():
        if sync(dt, closing, deadline=None if closing else now().replace(hour=9, minute=12, second=0)):
            put("full_status", get("sync"))
            return True
        put("full_status", get("sync"))
        if MODE == "full":
            return False
    else:
        put("full_status", dict(ok=False, date=dt, status="完整日增量未授权"))
    return lite.sync(dt, closing)


def records(df):
    return json.loads(df.to_json(orient="records", double_precision=15))


def observe(rows):
    if rows.empty:
        return []
    ok = rows.quality & rows.quote_ok & rows.warnings.eq("") & rows.est_net.gt(0)
    return rows[ok & rows["rank"].le(3)].ts_code.tolist()


def publish(dt, slot, rows, mood, release, complete):
    source = mood.iloc[0].auction_source
    allowed = (
        not limited() and release != lite.MODELS and complete and source != "missing" and mood.iloc[0].coverage >= 0.9
    )
    ideas = observe(rows) if allowed else []
    view = service.view(rows, mood)
    enriched = [
        dict(raw, **info)
        for raw, info in zip(records(rows.sort_values("rank")), view["rows"])
    ]
    result = dict(
        date=dt,
        slot=slot,
        release=release.name,
        at=now().isoformat(),
        mood=records(mood)[0],
        rows=enriched,
        ideas=ideas,
        complete=bool(allowed),
    )
    put(slot, result)
    if limited() or release == lite.MODELS:
        alert(dt + slot + "lite", slot + " 免费观察榜已更新，风控不完整，买入提醒停用")
    elif not allowed:
        alert(dt + slot + "gap", slot + " 竞价不完整或覆盖不足，已暂停买入观察提醒")
    for code in ideas:
        r = rows.loc[rows.ts_code.eq(code)].iloc[0]
        alert(
            dt + slot + code,
            f'{slot} 买入观察 · {r["name"]} {code} 第 {int(r["rank"])} 名，参考价 {r.px:.2f}，请复核盘口',
        )


def auction(dt):
    schedule = rec.build_schedule(dt)
    path = rec.SNAP_DIR / dt
    report = get("auction", {})
    if report.get("date") != dt:
        report = dict(date=dt, total=len(schedule), rounds={}, leaders=[])
    put("auction", report)
    universe = lite.universe(dt) if limited() else load_mainboard_universe()
    args = SimpleNamespace(batch=100, workers=16)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for target in schedule:
            label = target.strftime("%H%M%S")
            wait = (target - now().replace(tzinfo=None)).total_seconds()
            if label in report["rounds"] or wait < -2:
                continue
            time.sleep(max(0, wait))
            try:
                info = rec.run_round(universe, dt, label, args, executor=ex)
                x = pd.read_parquet(path / (label + ".parquet"))
                proxy = forward.proxy(x, dt)
                current = proxy[proxy.bid1.gt(0) & proxy.prev_close.gt(0)].copy()
                current["gap"] = current.bid1 / current.prev_close - 1
                current["matched"] = current[["bid_vol1", "ask_vol1"]].min(axis=1)
                current["net"] = current.bid_vol2 - current.ask_vol2
                if len(current) and label < "092500":
                    report["leaders"] = records(
                        current.nlargest(12, "matched")[
                            [
                                "ts_code",
                                "name",
                                "gap",
                                "bid1",
                                "matched",
                                "net",
                                "quote_time",
                            ]
                        ]
                    )
                count = proxy.ts_code.nunique()
                ok = (
                    not info["missing"]
                    and not info["stale_date"]
                    and count >= 0.9 * len(universe)
                )
            except Exception as exc:
                logging.warning("auction %s %s", label, type(exc).__name__)
                ok = False
                count = 0
            report["rounds"][label] = {"fresh": count, "ok": bool(ok)}
            report["at"] = now().isoformat()
            put("auction", report)
    report["complete"] = len(report["rounds"]) == len(schedule) and all(
        x["ok"] for x in report["rounds"].values()
    )
    put("auction", report)
    if not report["complete"]:
        alert(dt + "partial", "竞价轮次缺失或数据不新鲜，买入观察暂停")
    else:
        alert(
            dt + "auction",
            "集合竞价 58 轮采集完成，查看匹配量与未匹配差。个股质量将在早盘快照中核验。",
        )
    return report


def check_rules(rules, rows, stamp):
    active = []
    for r in rules:
        q = next((x for x in rows if x["ts_code"] == r["code"]), None)
        if not q:
            continue
        try:
            ts = datetime.strptime(q["quote_time"], "%Y%m%d%H%M%S").replace(tzinfo=CN)
            price = float(q["price"])
        except (KeyError, ValueError, TypeError):
            continue
        if not 0 < price < 1e6 or not 0 <= (stamp - ts).total_seconds() <= 20:
            continue
        active.append(dict(code=r["code"], price=price, at=q["quote_time"]))
        for key, text in [
            ("buy", "买入观察 ≤"),
            ("stop", "止损观察 ≤"),
            ("take", "止盈观察 ≥"),
        ]:
            level = r.get(key)
            if level and (price >= level if key == "take" else price <= level):
                alert(
                    stamp.strftime("%Y%m%d") + r["code"] + key + str(level),
                    f'{r["code"]} {text} {level:.2f} · 当前 {price:.2f}',
                )
    return active


def scan():
    rules = get("rules", [])
    if not rules:
        return
    rows = quotes.fetch_quotes([x["code"] for x in rules], timeout=3)["rows"]
    stamp = now()
    active = check_rules(rules, rows, stamp)
    put("watch", dict(at=stamp.isoformat(), quotes=active))
    if len(active) < len(rules):
        alert(
            day() + "stale" + stamp.strftime("%H"),
            "部分自选行情缺失或超时，相关价格提醒暂停",
        )


def prune(dt):
    for root in [rec.SNAP_DIR, rec.RAW_DIR, forward.ROOT / "forward"]:
        for p in root.glob("????????"):
            if p.is_symlink() or not p.name.isdigit() or p.name >= shift(dt, -30):
                continue
            for f in p.iterdir():
                if f.is_file() and f.name.endswith((".parquet", ".txt.gz")):
                    f.unlink()


def watch_loop():
    # A slow market-wide fetch must not block individual exit alerts.
    while True:
        start = time.monotonic()
        try:
            stamp = now()
            clock = stamp.strftime("%H%M%S")
            if "093000" <= clock <= "113000" or "130000" <= clock <= "150000":
                if session(stamp.strftime("%Y%m%d"))[1]:
                    scan()
        except Exception as exc:
            alert(
                day() + "watch" + now().strftime("%H"),
                "价格提醒行情异常 · " + type(exc).__name__,
            )
        time.sleep(max(1, 15 - (time.monotonic() - start)))


def run():
    if datetime.now().astimezone().utcoffset() != now().utcoffset():
        raise RuntimeError("Set TZ=Asia/Shanghai")
    threading.Thread(target=ranking.rolling, daemon=True).start()
    threading.Thread(target=watch_loop, daemon=True).start()
    while True:
        try:
            dt = day()
            clock = now().strftime("%H%M%S")
            put("worker", now().isoformat())
            # Retry after a reboot or failed update. No sync during the auction.
            closing = clock >= ("151000" if FREE or (MODE == "unified" and not os.getenv("DATAAPI_TOKEN")) else "180000")
            phase = (MODE + "-") + dt + ("close" if closing else "open")
            if (
                ("073000" <= clock < "091200" or closing)
                and get("done") != phase
                and time.time() > get("retry", 0)
            ):
                put("retry", time.time() + 900)
                if refresh(dt, closing):
                    put("done", phase)
                    prune(dt)
                else:
                    alert(
                        phase + "data",
                        "数据同步失败 · "
                        + get("sync")["table"]
                        + " "
                        + get("sync")["status"],
                    )
            clock = now().strftime("%H%M%S")
            if not "090000" <= clock <= "150000":
                time.sleep(10)
                continue
            prev, opened = session(dt)
            if not opened:
                time.sleep(30)
                continue
            status = get("sync", {})
            ready = (
                status.get("ok")
                and bool(status.get("free")) == limited()
                and status.get("through") == prev
                and time.time() > get("prepare_retry", 0)
            )
            if (
                ready
                and not prepared(dt)
                and clock < "150000"
                and not "091445" <= clock <= "092506"
            ):
                try:
                    prepare_day(dt, prev)
                except Exception:
                    put("prepare_retry", time.time() + 60)
                    raise
            ready = ready and prepared(dt)
            if "091445" <= clock <= "092506":
                auction(dt)
                time.sleep(1)
                continue
            if clock >= "092507" and get("auction", {}).get("date") != dt:
                put(
                    "auction",
                    dict(date=dt, total=58, rounds={}, leaders=[], complete=False),
                )
                alert(dt + "miss", "未采集今日竞价")
            if not ready and clock >= "091200":
                alert(dt + "data", "盘前数据未就绪，今日选股暂停")
            if (
                ready
                and "092507" <= clock < "092555"
                and get("0925", {}).get("date") != dt
            ):
                if time.time() >= get("auction_retry", 0):
                    put("auction_retry", time.time() + 9)
                    ranking.snapshot(dt, True)
                    alert(dt + "opening", "09:25 竞价观察榜已更新")
            if clock >= "092600" and get("0925", {}).get("date") != dt:
                alert(
                    dt + "opening_gap", "09:25 缺少完整行情或竞价特征，未发布当日排名"
                )
            slot = clock[:4]
            if (
                ready
                and slot in ["0935", "0940"]
                and clock[4:] >= "03"
                and get(slot, {}).get("date") != dt
            ):
                release = lite.MODELS if limited() else service.current()
                rows, mood = forward.capture(
                    release,
                    prior_file=lite.DIR / "prior" / (dt + ".parquet") if limited() else None,
                )
                if rows.empty and mood.empty:
                    raise ValueError("Missing mood")
                publish(
                    dt,
                    slot,
                    rows,
                    mood,
                    release,
                    get("auction", {}).get("complete", False),
                )
                continue

            for slot in ["0935", "0940"]:
                if clock[:4] > slot and get(slot, {}).get("date") != dt:
                    alert(dt + slot + "miss", slot + " 未取得有效观察快照")
        except Exception as exc:
            logging.exception("worker")
            alert(
                day() + "fail" + now().strftime("%H%M"),
                "任务异常 · " + type(exc).__name__,
            )
            time.sleep(4)
        time.sleep(1)


if __name__ == "__main__":
    run()
