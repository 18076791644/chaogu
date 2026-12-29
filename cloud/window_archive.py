"""Tencent-only forward archive. Never route these research scores to alerts."""

import json
import logging
import zlib
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from state import db, HOME, put
import free_mode
from dh.live import window_model as model, windows

ROOT = HOME / "window-research"
SLOTS = (935, 940, 955, 1000, 1005, 1430, 1445, 1450)


def read(key):
    with db() as c:
        hit = c.execute(
            "select payload from window_inputs where id=?", (key,)
        ).fetchone()
    if not hit:
        raise ValueError("missing minute " + key)
    raw = json.loads(zlib.decompress(hit[0]))
    at = datetime.fromisoformat(raw["at"])
    if at.strftime("%Y%m%d%H%M") != key or len(set(raw["expected"])) < 2500:
        raise ValueError("wrong minute or universe")
    return windows.validated(raw["rows"], at, raw["expected"])


def frame(day, t):
    x = read(day + f"{t:04}")
    first = x if t == 935 else read(day + "0935")
    x = x.copy()
    x["p935"] = x.ts_code.map(first.set_index("ts_code").price)
    x["trade_date"] = day
    if x.p935.notna().mean() < 0.95:
        raise ValueError("insufficient morning coverage")
    return x.sort_values("ts_code").reset_index(drop=True)


def save_day(day):
    close = pd.read_parquet(free_mode.DIR / (day + ".parquet"))
    if (
        set(close.source) != {"tencent"}
        or set(close.trade_date) != {day}
        or close.ts_code.duplicated().any()
        or len(close) < 2500
    ):
        raise ValueError("invalid closing source")
    for t in SLOTS:
        x = frame(day, t)
        a = x.merge(
            close[["ts_code", "close", "prev_close", "open", "limit_up", "st"]],
            on="ts_code",
            validate="1:1",
            suffixes=("", "_end"),
        )
        if len(a) < 0.95 * len(x) or any(
            not a[k].eq(a[k + "_end"]).all()
            for k in ("prev_close", "open", "limit_up", "st")
        ):
            raise ValueError("intraday and closing inputs disagree")
        # Construct the cross section before observing closing coverage.
        f = model.features(x)
        f["ts_code"] = x.ts_code
        free_mode.save(f.reset_index(drop=True), ROOT / str(t) / (day + ".parquet"))
    a = frame(day, 935)[["ts_code", "p935", "prev_close", "limit_up"]].merge(
        close[["ts_code", "close"]], on="ts_code", validate="1:1"
    )
    a["seal"] = (a.close - a.limit_up).abs().lt(0.005)
    free_mode.save(a, ROOT / "labels" / (day + ".parquet"))


def outcomes(days):
    a, b, c = [
        pd.read_parquet(ROOT / "labels" / (d + ".parquet")).set_index("ts_code")
        for d in days
    ]
    y = (b.p935 / b.prev_close).rename("overnight")
    return (
        a.join(y, how="inner")
        .join(b.seal.rename("next"), how="inner")
        .join(c.seal.rename("third"), how="inner")
    )


def nightly(day):
    try:
        if not free_mode.previous(day)[1]:
            return
        save_day(day)
        cal = free_mode.sessions()
        days = sorted(
            set(cal.loc[cal.is_open.eq(1) & cal.cal_date.le(day), "cal_date"])
        )[-122:]
        good = {p.stem for p in (ROOT / "labels").glob("*.parquet")}
        triples = [
            days[i : i + 3]
            for i in range(len(days) - 2)
            if set(days[i : i + 3]) <= good
        ]
        status = dict(date=day, mature=len(triples), shadow=False, ok=True)
        put("window_training", status)
        if len(triples) < 60 or triples[-1][-1] != day:
            return
        target = ROOT / "models" / day
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as tmp:
                stage = Path(tmp) / day
                stage.mkdir()
                ys = {d[0]: outcomes(d) for d in triples}
                for t in SLOTS:
                    fs, labels = [], []
                    for d, y in ys.items():
                        f = pd.read_parquet(ROOT / str(t) / (d + ".parquet")).set_index(
                            "ts_code"
                        )
                        ids = f.index.intersection(y.index)
                        a = y.loc[ids]
                        f = f.loc[ids]
                        net = (
                            a.close / (a.prev_close * (1 + f.gain)) * a.overnight - 1
                        ).clip(-0.2, 0.2)
                        fs.append(f)
                        labels.append(
                            pd.DataFrame(
                                dict(
                                    net=net,
                                    seal=a.seal,
                                    loss=net.lt(-0.03),
                                    triple=a.seal & a.next & a.third,
                                )
                            )
                        )
                    label = pd.concat(labels, ignore_index=True)
                    if label.triple.sum() < 10:
                        raise ValueError("insufficient streak labels")
                    for h, m in model.fit(
                        pd.concat(fs, ignore_index=True), label
                    ).items():
                        m.save_model(str(stage / f"{t}-{h}.txt"))
                (stage / "sessions.json").write_text(json.dumps(triples))
                stage.rename(target)
        put("window_training", dict(status, shadow=True))
    except Exception as exc:
        logging.exception("forward archive unavailable")
        put("window_training", dict(date=day, ok=False, reason=type(exc).__name__))


def replay(day, t):
    from lightgbm import Booster

    prev, opened = free_mode.previous(day)
    if not opened or prev >= day or t not in SLOTS:
        raise ValueError("invalid checkpoint")
    root = ROOT / "models" / prev
    models = {h: Booster(model_file=str(root / f"{t}-{h}.txt")) for h in model.HEADS}
    return model.select(model.score(frame(day, t), models))


def observe(day, t):
    if t not in SLOTS:
        return
    try:
        prev, _ = free_mode.previous(day)
        if (ROOT / "models" / prev).is_dir():
            out = replay(day, t)
            free_mode.save(out, ROOT / "predictions" / f"{day}-{t}.parquet")
    except Exception:
        logging.exception("shadow comparison unavailable")
