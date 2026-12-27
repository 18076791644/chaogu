"""Shared single-user service state. No market data or credentials in git."""

from pathlib import Path
import os, json, sqlite3, time
from datetime import datetime, timezone, timedelta
from contextlib import contextmanager

CN = timezone(timedelta(hours=8))
HOME = Path(os.getenv("DRAGON_HOME", "data/cloud")).resolve()
HOME.mkdir(parents=True, exist_ok=True)


def now():
    return datetime.now(CN)


def day():
    return now().strftime("%Y%m%d")


@contextmanager
def db():
    c = sqlite3.connect(HOME / "state.db", timeout=10)
    try:
        with c:
            c.execute("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY,v TEXT)")
            c.execute(
                "CREATE TABLE IF NOT EXISTS alerts(id TEXT PRIMARY KEY, stamp INTEGER, message TEXT, status TEXT, attempts INTEGER DEFAULT 0, retry INTEGER DEFAULT 0)"
            )
            yield c
    finally:
        c.close()


def put(k, v):
    with db() as c:
        c.execute(
            "insert or replace into kv values(?,?)",
            (k, json.dumps(v, ensure_ascii=False, allow_nan=False)),
        )


def get(k, default=None):
    with db() as c:
        r = c.execute("select v from kv where k=?", (k,)).fetchone()
    return json.loads(r[0]) if r else default


def alert(key, msg):
    with db() as c:
        c.execute(
            "insert or ignore into alerts(id,stamp,message,status) values(?,?,?,'queued')",
            (key, int(time.time()), msg),
        )


def configure():
    # Called before importing dh. Never fall back to workstation paths.
    paths = {
        "PARQUET_DIR": "empty",
        "CLEAN_DIR": "tables",
        "DERIVED_DIR": "derived",
        "DATA_DIR": "auction",
        "L2_DIR": "l2",
        "INC_DIR": "empty",
    }
    for k, v in paths.items():
        os.environ["DH_" + k] = str(HOME / v)
