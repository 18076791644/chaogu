"""Open the same private web origin via pinned SSH, without saving a long-term key here."""

from pathlib import Path
import os
import socket
import subprocess
import sys
import re
import webbrowser


def run():
    home = Path.home() / ".ssh"
    host = os.getenv("DRAGON_HOST") or (home / "dragon-host").read_text().strip()
    if not re.fullmatch(r"[a-zA-Z0-9.-]+", host):
        raise ValueError("Invalid host")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = 'cd tiger && DRAGON_HOME="$PWD/data/cloud" PYTHONPATH=cloud python3 -c \'import hashlib,secrets,time,state; code=secrets.token_urlsafe(32);state.put("pair-"+hashlib.sha256(code.encode()).hexdigest(),int(time.time())+60);print(code)\' && exec cat >/dev/null'
    args = [
        "ssh",
        "-T",
        "-o",
        "UserKnownHostsFile=" + str(home / "dragon-ecs-known"),
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-i",
        str(home / "dragon-ecs-guangzhou"),
        "-L",
        f"127.0.0.1:{port}:127.0.0.1:8787",
        "dragon@" + host,
        server,
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            code = proc.stdout.readline().decode().strip()
            if not re.fullmatch(r"[a-zA-Z0-9_-]{43}", code):
                raise RuntimeError("云端连接失败，请检查网络和专用密钥")
            url = f"http://127.0.0.1:{port}/#pair={code}"
            if "--test" in sys.argv:
                from playwright.sync_api import sync_playwright

                with sync_playwright() as pw:
                    browser = pw.chromium.launch(channel="chrome", headless=True)
                    for width in (360, 1440):
                        page = browser.new_page(viewport=dict(width=width, height=850))
                        page.set_default_timeout(20000)
                        page.on("pageerror", lambda e: print("ERROR", str(e)[:100]))
                        if width == 360:
                            page.goto(url)
                            page.locator("#desk").wait_for()
                            storage = page.context.storage_state()
                        else:
                            page = browser.new_page(
                                storage_state=storage,
                                viewport=dict(width=width, height=850),
                            )
                        page.goto(url.split("#")[0] + "desk/")
                        page.locator("nav button").first.wait_for()
                        for item in page.locator("nav button").all():
                            item.click()
                            page.wait_for_timeout(600)
                            page.get_by_text("正在读取数据…", exact=True).wait_for(
                                state="hidden"
                            )
                            print(
                                width,
                                item.inner_text(),
                                page.locator("#body")
                                .inner_text()[:32]
                                .replace("\n", " "),
                                page.evaluate(
                                    "() => document.documentElement.scrollWidth"
                                ),
                                flush=True,
                            )
                    browser.close()
                return
            if not webbrowser.open(url):
                raise RuntimeError("请设置默认浏览器")
            print("云端已连接。使用期间请保留此窗口，结束时按 Ctrl+C。")
            proc.wait()
        finally:
            proc.terminate()


if __name__ == "__main__":
    run()
