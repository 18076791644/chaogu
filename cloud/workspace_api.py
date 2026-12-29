"""Single authenticated research and live workspace for both screen sizes."""

import json
import os
from pathlib import Path
import re
import threading
from functools import lru_cache
from flask import request, send_from_directory, abort
from state import HOME, get, db, day

DESK = Path(__file__).resolve().parents[1] / "desktop"
bundle = HOME / "research"
lock = threading.Lock()


@lru_cache(maxsize=1)
def engine():
    import sys

    sys.path.insert(0, str(DESK))
    for key, value in {
        "CLEAN_DIR": bundle / "tables",
        "PARQUET_DIR": bundle / "empty",
        "INC_DIR": bundle / "empty",
        "DERIVED_DIR": bundle / "derived",
        "L2_DIR": bundle / "l2",
        "DATA_DIR": HOME / "auction",
    }.items():
        os.environ["DH_" + key] = str(value)
    import terminal

    return terminal


def profile(req):
    key = req.get("key")
    with db() as c:
        if key is not None:
            if not isinstance(key, str) or not re.fullmatch(
                r"(favs|memo:\d{8}:\d{6}\.(SH|SZ|BJ))", key
            ):
                raise ValueError("无效的记录")
            value = req.get("value")
            c.execute("begin immediate")
            if key == "favs":
                code = req.get("code", "")
                if not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", code):
                    raise ValueError("无效代码")
                old = c.execute("select v from kv where k='desk:favs'").fetchone()
                items = json.loads(old[0]) if old else []
                items = [i for i in items if i != code]
                if req.get("add"):
                    items.append(code)
                if len(items) > 60:
                    raise ValueError("最多 60 只")
                value = items
            elif value is not None and (
                not isinstance(value, str) or len(value) > 4000
            ):
                raise ValueError("笔记最多 4000 字")
            if value is None:
                c.execute("delete from kv where k=?", ("desk:" + key,))
            else:
                c.execute(
                    "insert or replace into kv values(?,?)",
                    ("desk:" + key, json.dumps(value)),
                )
        return {
            k[5:]: json.loads(v)
            for k, v in c.execute("select k,v from kv where k like 'desk:%'")
        }


def dispatch(req):
    cmd = req.get("cmd")
    if cmd == "ping":
        return None
    if cmd == "profile":
        return profile(req)
    if cmd == "pulse_forward":
        result = []
        for slot in ("0935", "0940"):
            s = get(slot)
            if s and s["date"] == req.get("dt"):
                result.append(
                    dict(
                        stamp=slot + "00",
                        rows=s["rows"],
                        state=[s["mood"]],
                        cloud=True,
                        complete=s["complete"],
                    )
                )
        if result or req.get("dt") == day():
            return result
        # Prior sessions remain readable after today's slots overwrite the live keys.
        return engine().call(req)
    if cmd == "catalog":
        return json.loads((bundle / "catalog.json").read_text())
    if cmd not in (
        "health",
        "directory",
        "calendar",
        "pulse_day",
        "pulse_report",
        "pulse_cases",
        "pulse_replay",
        "research",
        "session",
        "replay",
        "candles",
        "tape",
        "quotes",
        "pulse_marks",
        "marks",
        "forward",
    ):
        raise ValueError("实时采集由服务器统一调度，请查看实时榜")
    t = engine()
    result = t.call(req)
    if cmd == "health":
        result["cloud"] = True
    return result


def install(app):
    @app.get("/desk/")
    @app.get("/desk/<name>")
    def desk(name="index.html"):
        if name not in ("index.html", "app.js", "main.css", "mark.svg"):
            abort(404)
        return send_from_directory(DESK, name)

    @app.post("/api/desk")
    def call():
        req = request.get_json()
        if not isinstance(req, dict):
            abort(400)
        try:
            with lock:
                return {"data": dispatch(req)}
        except (ValueError, KeyError, TypeError) as e:
            return {"error": str(e)[:150]}
        except Exception:
            app.logger.exception("workspace")
            return {"error": "研究数据暂不可用，请检查数据中心"}
