"""Print one local-only, single-use pairing link to a trusted SSH client."""

import hashlib
import ipaddress
import json
from pathlib import Path
import secrets
import subprocess
import time
from state import db

root = Path.home() / "tiger" / "private"
cmd = [str(root / "tailscale"), "--socket=" + str(root / "ts.sock")]


def status():
    return json.loads(subprocess.check_output(cmd + ["status", "--json"]))


def link():
    if not (root / "ts.sock").exists():
        subprocess.run(["sh", "cloud/private.sh"], check=True)
    s = status()
    if s["BackendState"] != "Running":
        if (
            not s.get("AuthURL")
            or not (root / "login-start").exists()
            or time.time() - (root / "login-start").stat().st_mtime > 480
        ):
            (root / "login-start").touch()
            subprocess.run(
                cmd
                + [
                    "up",
                    "--hostname=dragon-mobile",
                    "--accept-dns=false",
                    "--accept-routes=false",
                    "--timeout=6s",
                ],
                capture_output=True,
                timeout=10,
            )
        return status().get("AuthURL", "")
    subprocess.run(["sh", "cloud/private.sh"], check=True)
    conf = subprocess.check_output(cmd + ["serve", "status", "--json"])
    if b"127.0.0.1:8787" not in conf:
        raise RuntimeError("Private proxy is not ready")
    ip = next(v for v in s["TailscaleIPs"] if ipaddress.ip_address(v).version == 4)
    code = secrets.token_urlsafe(32)
    with db() as c:
        c.execute("delete from kv where k like 'pair-%'")
        c.execute(
            "insert into kv values(?,?)",
            (
                "pair-" + hashlib.sha256(code.encode()).hexdigest(),
                str(int(time.time()) + 300),
            ),
        )
    return "http://" + ip + "/#pair=" + code


if __name__ == "__main__":
    print(link())
