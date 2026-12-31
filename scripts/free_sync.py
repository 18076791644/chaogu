"""Pull only verified archives from the user's pinned SSH host, separate from member data."""

from pathlib import Path
from datetime import datetime
import hashlib, json, re, subprocess, tarfile, sys


def verify(path, day, digest):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    if h.hexdigest() != digest:
        raise ValueError("checksum")
    with tarfile.open(path, "r:") as tar:
        for m in tar:
            if not m.isfile() or not re.fullmatch(
                r"[a-zA-Z0-9_]+\.(parquet|json)", m.name
            ):
                raise ValueError("member")
        report = json.load(tar.extractfile("manifest.json"))
        if report["day"] != day or report["rows"] <= 0:
            raise ValueError("manifest")
        return report


def main():
    test = sys.argv[1:] == ["--check"]
    dest = Path("E:/tigerboard_data/free_archive")
    if test:
        dest = dest / "check"
    dest.mkdir(parents=True, exist_ok=True)
    import msvcrt

    lock = (dest / "sync.lock").open("a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)

    def log(*args):
        with (dest / "sync.log").open("a", encoding="utf8") as f:
            print(datetime.now(), *args, file=f)

    ssh = Path.home() / ".ssh"
    host = (ssh / "dragon-host").read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        raise ValueError("host")
    remote = "dragon@" + host
    root = "tiger/data/cloud/free_archive" + ("/check" if test else "")
    opts = [
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "UserKnownHostsFile=" + str(ssh / "dragon-ecs-known"),
        "-i",
        str(ssh / "dragon-ecs-guangzhou"),
    ]

    def run(cmd):
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=600,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if proc.returncode:
            raise RuntimeError(cmd[0])
        return proc.stdout.decode()

    try:
        listing = run(["ssh", *opts, remote, "cd " + root + " && cat ????????.sha256"])
        files = re.findall(r"^([a-f0-9]{64})  ([0-9]{8})\.tar$", listing, re.M)
        if not files:
            raise ValueError("no archives")
        for digest, day in files:
            target = dest / (day + ".tar")
            proof = target.with_suffix(".sha256")
            if target.exists() and proof.exists() and proof.read_text() == digest:
                continue
            tmp = target.with_suffix(".part")
            run(["scp", "-q", *opts, remote + ":" + root + "/" + target.name, str(tmp)])
            info = verify(tmp, day, digest)
            tmp.replace(target)
            target.with_suffix(".json").write_text(json.dumps(info, indent=2))
            proof.write_text(digest)
            log(day, info["rows"], info["complete"], info["expected"])
        log("verified through", files[-1][1])
    except Exception as exc:
        log("error", type(exc).__name__)
        raise


if __name__ == "__main__":
    main()
