"""Read-only market observations. A failed poll never overwrites a valid snapshot."""
import json
import zlib

CHECKPOINTS = (935, 940, 955, 1000, 1005, 1015, 1415, 1430, 1445, 1450)
SAMPLES = {t + j for t in CHECKPOINTS for j in (0, 2, 3)}
FIELDS = ("ts_code", "name", "price", "open", "prev_close", "limit_up", "limit_down",
          "source", "quote_time", "bid1", "ask1", "bid1_vol", "ask1_vol", "volume")
import time
import logging
from state import now, put, db
from dh.live import quotes, windows
from datetime import timedelta
import free_mode


def record(stamp, response, expected):
    if response["failed"]:
        raise ValueError("incomplete batch")
    result = windows.live(response["rows"], stamp, expected)
    key = stamp.strftime("%Y%m%d%H%M")
    result["id"] = key
    raw = None
    if int(key[-4:]) in SAMPLES:
        full = dict(at=result["at"], expected=sorted(expected),
                    rows=[{k:r.get(k) for k in FIELDS} for r in response["rows"]])
        raw = zlib.compress(json.dumps(full, allow_nan=False, ensure_ascii=False).encode(), 3)
    # Only the first successful observation per minute is immutable.
    with db() as c:
        c.execute("create table if not exists windows(id text primary key, data text)")
        inserted = c.execute("insert or ignore into windows values(?,?)",
                  (key, json.dumps(result, allow_nan=False, ensure_ascii=False)))
        if inserted.rowcount and raw:
            c.execute("create table if not exists window_inputs(id text primary key, payload blob not null)")
            c.execute("insert into window_inputs values(?,?)", (key, raw))
        c.execute("delete from windows where id < ?", ((stamp-timedelta(days=90)).strftime("%Y%m%d%H%M"),))
        saved = json.loads(c.execute("select data from windows where id=?", (key,)).fetchone()[0])
    put("window_view", saved)
    put("window_health", dict(ok=True, at=stamp.isoformat()))


def history(date, key):
    with db() as c:
        if not c.execute("select 1 from sqlite_master where type='table' and name='windows'").fetchone():
            return dict(keys=[], snapshot=None)
        ids = [r[0] for r in c.execute(
            "select id from windows where id between ? and ? order by id desc",
            (date+"0000",date+"2359"))]
        item = c.execute("select data from windows where id=?", (key,)).fetchone() if key in ids else None
        return dict(keys=ids, snapshot=json.loads(item[0]) if item else None)


def poll(stamp, dt):
    expected = free_mode.universe(dt)
    if len(expected) < 2500:
        raise ValueError("small universe")
    response = quotes.fetch_quotes(expected, source="tencent", batch=100, workers=6, timeout=4)
    receipt = now()
    if receipt.strftime("%Y%m%d%H%M") != stamp.strftime("%Y%m%d%H%M"):
        raise ValueError("crossed minute")
    record(receipt, response, expected)
    from window_archive import observe
    observe(dt, int(stamp.strftime("%H%M")))


def rolling():
    last = None
    while True:
        try:
            stamp = now()
            dt, key = stamp.strftime("%Y%m%d"), stamp.strftime("%Y%m%d%H%M")
            t = int(key[-4:])
            if (930 <= t < 1130 or 1300 <= t < 1457) and key != last and stamp.second >= 3:
                if free_mode.previous(dt)[1]:
                    poll(stamp, dt)
                last = key
        except Exception as exc:
            put("window_health", dict(ok=False, at=now().isoformat(), reason=type(exc).__name__))
            logging.exception("window observation rejected")
            time.sleep(12)
        time.sleep(2)
