"""Durable in-app alerts with optional single-device Web Push."""

import os, time, json, base64
from state import db, get, put, HOME
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import serialization as ser


def init():
    path = HOME / "push.pem"
    if not path.exists():
        key = ec.generate_private_key(ec.SECP256R1())
        with open(path, "xb") as out:
            out.write(
                key.private_bytes(
                    ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()
                )
            )
        path.chmod(0o600)
    key = ser.load_pem_private_key(path.read_bytes(), password=None)
    raw = key.public_key().public_bytes(
        ser.Encoding.X962, ser.PublicFormat.UncompressedPoint
    )
    put("public", base64.urlsafe_b64encode(raw).decode().rstrip("="))


def deliver(send):
    t = int(time.time())
    with db() as c:
        c.execute(
            "update alerts set status='expired' where status='queued' and stamp<?",
            (t - 120,),
        )
        job = c.execute(
            "select id,message,attempts,stamp from alerts where status='queued' and retry<=? order by rowid limit 1",
            (t,),
        ).fetchone()
    if not job:
        return False
    key, msg, n, stamp = job
    sub = get("subscription")
    status = "local"
    if sub:
        try:
            send(
                subscription_info=sub,
                data=json.dumps(dict(message=msg, key=key, expires=stamp + 120)),
                vapid_private_key=str(HOME / "push.pem"),
                vapid_claims={"sub": os.environ["PUSH_CONTACT"]},
                ttl=max(1, stamp + 120 - t),
                timeout=8,
            )
            status = "sent"
        except Exception as exc:
            if getattr(getattr(exc, "response", None), "status_code", 0) in (404, 410):
                if get("subscription") == sub:
                    put("subscription", None)
                status = "failed"
            else:
                status = "queued" if n < 3 else "failed"
    with db() as c:
        c.execute(
            "update alerts set status=?,attempts=attempts+1,retry=? where id=?",
            (status, t + 5 * 3**n, key),
        )
    return True


if __name__ == "__main__":
    from pywebpush import webpush

    init()
    while True:
        if not deliver(webpush):
            time.sleep(2)
