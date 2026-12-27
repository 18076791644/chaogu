"""Local, observation-only PC host. No brokerage API or remote assets."""

import argparse
import json
import os
from pathlib import Path
import urllib.request
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from functools import lru_cache
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from dh import backend
from dh.data.duck import connect, src
from dh.pulse.auction import RAW
from dh.pulse.service import date_key


TOKEN = secrets.token_hex(32)
allowed = set(backend.MODES) - {"rebuild", "pulse_build"}
gate = threading.Lock()


@lru_cache(maxsize=1)
def names():
    with connect(3) as c:
        return dict(
            c.execute(f"select ts_code,name from {src('stock_basic')}").fetchall()
        )


@lru_cache(maxsize=4)
def tape(dt):
    """15-second historical price and matched volume, excluding later trading."""
    f = RAW / (date_key(dt) + ".parquet")
    if not f.exists():
        return {}
    with connect(3) as c:
        c.read_parquet(str(f)).create_view("ticks")
        data = c.execute(
            """with a as (select ts_code, (time//100000-915)*60+time%100000//1000 t,
            case when time>=92500000 then price else bid_px1 end/10000.0 px,
            case when time<92500000 then least(bid_vol1,ask_vol1) end vol,
            case when time<92500000 then bid_vol2-ask_vol2 end delta
            from ticks where time between 91500000 and 92506000
            qualify row_number() over(partition by ts_code,time//100000,time%100000//15000 order by time desc)=1)
            select ts_code,t,px,vol,delta from a where px>0 order by ts_code,t"""
        ).fetchall()
    result = {}
    for code, *row in data:
        result.setdefault(code, []).append(row)
    return result


def call(req):
    cmd = req.get("cmd")
    if cmd == "pulse_forward" and os.getenv("DRAGON_URL"):
        import requests

        url = os.environ["DRAGON_URL"].rstrip("/")
        if not url.startswith("https://"):
            raise ValueError("云端地址需要 HTTPS")
        response = requests.get(
            url + "/api/state",
            headers={"Authorization": "Bearer " + os.environ["DRAGON_KEY"]},
            timeout=8,
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise ValueError("云端快照读取失败，请检查地址和密钥")
        data = response.json()
        return [
            dict(
                stamp=k + "00",
                rows=data[k]["rows"],
                state=[data[k]["mood"]],
                cloud=True,
                complete=data[k]["complete"],
            )
            for k in ("0935", "0940")
            if data.get(k) and data[k]["date"] == date_key(req["dt"])
        ]
    if cmd == "health":
        return {**backend.dispatch(**req), "cloud": bool(os.getenv("DRAGON_URL"))}
    if cmd == "candles":
        code = req["code"]
        start, end = date_key(req["dt"]), date_key(req["end"])
        if start > end:
            raise ValueError("Invalid execution interval")
        with connect(3) as c:
            data = c.execute(
                f"""select trade_date,open,high,low,close from {src("daily")}
                 where ts_code=? and trade_date between strftime(strptime(?,'%Y%m%d')-interval 35 day,'%Y%m%d') and ?
                 order by trade_date""",
                [code, start, end],
            ).df()
        return backend.records(data)
    if cmd == "directory":
        return names()
    if cmd == "tape":
        dt = date_key(req["dt"])
        codes = req.get("codes", [])
        if not isinstance(codes, list) or len(codes) > 700:
            raise ValueError("Invalid list")
        ticks = tape(dt)
        return {k: ticks[k] for k in codes if k in ticks}
    if cmd not in allowed:
        raise ValueError("Unknown operation")
    if cmd == "quotes":
        return backend.dispatch(**req)
    with gate:
        return backend.dispatch(**req)


class UI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def trusted(self):
        return self.headers.get("Host") == self.server.address

    def reply(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = urlsplit(self.path).path
        if not self.trusted() or route not in (
            "/",
            "/app.js",
            "/main.css",
            "/mark.svg",
        ):
            return self.send_error(404)
        f = HERE / ("index.html" if route == "/" else route[1:])
        self.reply(
            f.read_text(encoding="utf-8-sig").replace("HOST_TOKEN", TOKEN).encode(),
            {
                ".html": "text/html",
                ".js": "text/javascript",
                ".css": "text/css",
                ".svg": "image/svg+xml",
            }[f.suffix],
        )

    def do_POST(self):
        if (
            not self.trusted()
            or self.headers.get("X-Session") != TOKEN
            or self.path != "/api"
        ):
            return self.send_error(403)
        self.server.last = time.monotonic()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 50000:
                raise ValueError("Invalid request")
            req = json.loads(self.rfile.read(size))
            body = json.dumps(
                {"data": None if req.get("cmd") == "ping" else call(req)},
                ensure_ascii=False,
                allow_nan=False,
            )
        except Exception as exc:
            body = json.dumps({"error": str(exc)[:300]})
        self.reply(body.encode(), "application/json")


def serve():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--port", type=int, default=17835)
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    try:
        http = ThreadingHTTPServer(("127.0.0.1", args.port), UI)
        http.address = f"127.0.0.1:{http.server_port}"
        url = "http://" + http.address + "/"
    except OSError:
        if args.no_window:
            raise
        with urllib.request.urlopen(url, timeout=2) as existing:
            if "猎龙台" not in existing.read(4096).decode():
                raise
        http = None
    if sys.stdout:
        print(url, flush=True)
    if args.no_window:
        return http.serve_forever()
    browsers = [
        Path(os.getenv(var, ".")) / name
        for var in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")
        for name in (
            "Microsoft/Edge/Application/msedge.exe",
            "Google/Chrome/Application/chrome.exe",
        )
    ]
    exe = next((p for p in browsers if p.exists()), None)
    if exe:
        subprocess.Popen(
            [
                str(exe),
                "--app=" + url,
                "--window-size=1580,990",
                "--no-first-run",
                "--user-data-dir="
                + str(Path(os.getenv("LOCALAPPDATA")) / "DragonDesk"),
            ]
        )
    else:
        webbrowser.open(url)
    if not http:
        return
    http.last = time.monotonic()
    http.timeout = 2
    while time.monotonic() - http.last < 180:
        http.handle_request()
    http.server_close()


if __name__ == "__main__":
    serve()
