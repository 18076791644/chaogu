"""Run locally on the trusted PC. Requires qrcode and Pillow."""

from pathlib import Path
import re, subprocess, sys, tkinter as tk, webbrowser
import time
import qrcode
from PIL import ImageTk


def main(host):
    home = Path.home() / ".ssh"
    cmd = [
        "ssh",
        "-o",
        "UserKnownHostsFile=" + str(home / "dragon-ecs-known"),
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=12",
        "-i",
        str(home / "dragon-ecs-guangzhou"),
        "dragon@" + host,
        'cd tiger && DRAGON_HOME="$PWD/data/cloud" python3 cloud/pair.py',
    ]
    link = subprocess.check_output(cmd, timeout=35).decode().strip()
    if re.fullmatch(r"https://login[.]tailscale[.]com/[a-zA-Z0-9_/-]+", link):
        webbrowser.open(link)
        print("请登录本人 Tailscale，批准 dragon-mobile。等待配对，最多 5 分钟。")
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            time.sleep(6)
            link = subprocess.check_output(cmd, timeout=35).decode().strip()
            if link.startswith("http://100."):
                break
    if not re.fullmatch(r"http://100[.]\d+[.]\d+[.]\d+/#pair=[a-zA-Z0-9_-]{43}", link):
        raise RuntimeError("Reopen in one minute after pairing")
    window = tk.Tk()
    window.title("猎龙台 · 私密配对")
    image = ImageTk.PhotoImage(qrcode.make(link).get_image())
    tk.Label(
        window,
        text="安卓开启 Tailscale 后用系统相机扫码，选择浏览器打开。\n仅限本人，五分钟内有效，请勿转发。",
        font=("Microsoft YaHei", 12),
    ).pack(pady=12)
    tk.Label(window, image=image).pack()
    tk.Label(window, text="配对后收藏 " + link.split("#")[0]).pack(pady=12)
    window.after(300000, window.destroy)
    window.mainloop()


if __name__ == "__main__":
    main(sys.argv[1])
