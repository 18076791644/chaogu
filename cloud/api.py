"""Single-owner mobile API. Expose only through HTTPS."""

from dh.live.windows import phase
from state import HOME, db, put, get, alert, day, now
from flask import Flask, request, abort, send_from_directory
import secrets, os, re, time, hashlib
from pathlib import Path
from urllib.parse import urlsplit

app = Flask(__name__, static_folder=None)
import workspace_api

workspace_api.install(app)
app.config["MAX_CONTENT_LENGTH"] = 16384
ROOT = Path(__file__).parent / "mobile"


@app.before_request
def auth():
    if request.path.startswith("/api/"):
        token = os.environ.get("DRAGON_KEY", "")
        if len(token) < 32 or not secrets.compare_digest(
            request.headers.get("Authorization", "").encode(),
            ("Bearer " + token).encode(),
        ):
            abort(401)
        if request.method == "POST" and not request.is_json:
            abort(415)


@app.after_request
def headers(resp):
    resp.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; style-src 'self' 'unsafe-inline'",
        }
    )
    if (
        request.path in ("/api/state", "/api/desk")
        and resp.status_code == 200
        and request.accept_encodings["gzip"] > 0
        and resp.calculate_content_length() > 4096
    ):
        import gzip

        resp.set_data(gzip.compress(resp.get_data(), compresslevel=2))
        resp.headers["Content-Encoding"] = "gzip"
        resp.vary.add("Accept-Encoding")
    return resp


@app.get("/download/dragon.apk")
def download():
    return send_from_directory(
        HOME / "releases", "dragon.apk", as_attachment=True,
        mimetype="application/vnd.android.package-archive",
    )


@app.post("/api/app-pair")
def app_pair():
    short = secrets.token_hex(8).upper()
    digest = hashlib.sha256(("android:" + short).encode()).hexdigest()
    with db() as c:
        c.execute("delete from kv where k like 'android-pair-%'")
        c.execute("insert into kv values (?,?)",
                  ("android-pair-" + digest, str(int(time.time()) + 300)))
    return {"code": short}


@app.post("/pair")
def pair():
    if not request.is_json:
        abort(415)
    body = request.get_json()
    code = body.get("code") if isinstance(body, dict) else None
    prefix = "pair-"
    if isinstance(code, str) and re.fullmatch("[A-F0-9]{16}", code):
        prefix = "android-pair-"
        code = "android:" + code
    elif not isinstance(code, str) or len(code) < 32:
        abort(401)
    digest = hashlib.sha256(code.encode()).hexdigest()
    with db() as c:
        deleted = c.execute(
            "delete from kv where k=? and cast(v as integer)>?",
            (prefix + digest, int(time.time())),
        )
        if deleted.rowcount != 1:
            abort(401)
    return {"key": os.environ["DRAGON_KEY"]}


@app.get("/")
@app.get("/<name>")
def static_file(name="index.html"):
    if name not in (
        "index.html",
        "app.js",
        "windows.js",
        "style.css",
        "sw.js",
        "app.webmanifest",
        "icon.svg",
        "icon192.png",
        "icon512.png",
    ):
        abort(404)
    return send_from_directory(ROOT, name)


@app.get("/api/android-alerts")
def android_alerts():
    stamp = int(time.time())
    with db() as c:
        rows = c.execute(
            "select rowid,stamp,message from alerts where stamp between ? and ? "
            "order by rowid desc limit 80", (stamp - 120, stamp)
        ).fetchall()
    return {"now": stamp, "events": rows[::-1]}


@app.get("/api/windows")
def windows_history():
    from window_feed import history
    date = request.args.get("date", "")
    key = request.args.get("key", "")
    if not re.fullmatch("[0-9]{8}", date) or (key and not re.fullmatch(date+"[0-9]{4}", key)):
        abort(400)
    return history(date, key)


@app.get("/api/state")
def state():
    with db() as c:
        events = c.execute(
            "select stamp,message,status from alerts order by rowid desc limit 80"
        ).fetchall()
    return dict(
        window_phase=phase(int(now().strftime("%H%M"))),
        date=day(),
        at=now().isoformat(),
        events=events,
        public=get("public"),
        subscribed=bool(get("subscription")),
        **{
            k: get(k)
            for k in [
                "rules",
                "watch",
                "worker",
                "sync",
                "window_view",
                "window_health",
                "prepared_kind",
                "prepared",
                "auction",
                "0925",
                "live",
                "0935",
                "0940",
            ]
        }
    )


def valid_rule(data):
    if not isinstance(data, dict) or not re.fullmatch(
        r"(?:60[0-9]{4}\.SH|00[0-9]{4}\.SZ)", str(data.get("code"))
    ):
        return False
    vals = [data.get(k) for k in ("buy", "stop", "take")]
    if not any(vals) or not all(
        v is None or type(v) in (int, float) and 0 < v < 100000 for v in vals
    ):
        return False
    return not (vals[1] and vals[2] and vals[1] >= vals[2])


@app.post("/api/rules")
def rules():
    items = request.json
    if (
        not isinstance(items, list)
        or len(items) > 40
        or not all(map(valid_rule, items))
        or len({i["code"] for i in items}) != len(items)
    ):
        abort(400)
    put(
        "rules",
        [{key: i.get(key) for key in ["code", "buy", "stop", "take"]} for i in items],
    )
    return {"ok": True}


@app.post("/api/push")
def subscribe():
    data = request.json
    if data == {}:
        put("subscription", None)
        return {"ok": True}
    if not isinstance(data, dict) or not isinstance(data.get("endpoint"), str):
        abort(400)
    u = urlsplit(data["endpoint"])
    if u.scheme != "https" or u.netloc not in {
        "fcm.googleapis.com",
        "updates.push.services.mozilla.com",
        "web.push.apple.com",
        "wns2-par02p.pushwns.com",
    }:
        abort(400)
    keys = data.get("keys")
    if not isinstance(keys, dict) or not all(
        re.fullmatch("[A-Za-z0-9_-]{16,140}={0,2}", str(keys.get(k)))
        for k in ("auth", "p256dh")
    ):
        abort(400)
    put("subscription", dict(endpoint=data["endpoint"], keys=keys))
    alert(secrets.token_hex(12), "猎龙台 · 测试通知，请确认手机是否收到")
    return {"ok": True}


if __name__ == "__main__":
    if len(os.getenv("DRAGON_KEY", "")) < 32:
        raise SystemExit("Missing DRAGON_KEY")
    from waitress import serve

    serve(
        app,
        host=os.getenv("BIND", "127.0.0.1"),
        port=int(os.getenv("PORT", "8787")),
        threads=4,
    )
