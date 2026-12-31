"""Leg 1 prior experiment. Keep D116 features, filters and account unchanged."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from dh.free_v3.model import (
    KEY,
    STATE,
    START,
    DEV,
    END,
    CHIPS,
    COST,
    attach,
    read,
    features,
    inputs,
    fields,
    fit_model,
    score,
    db,
)
from dh.free_v3.replay import run, digest
from dh.sim.account import Bar, price, shares, fee

BASE = Path("../audit_free/free_v3")
HEADS = ("hold", "day5", "chain", "jackpot", "blocked")
MODES = ("hold", "day5", "chain", "jackpot", "risk")
CFG = (True, True, "trap")


def targets(entry, future):
    """future contains trading dates, with None for unavailable bars."""
    px, _ = price(entry, True)
    if px is None or not (qty := shares(10000, px)):
        return {}
    cost = qty * px + fee(qty * px, True)
    out = {}
    prev = entry
    pending = False
    chain = True
    for age, (day, bar) in enumerate(future, 1):
        sealed = prev is not None and round(prev.close, 2) == round(prev.up, 2)
        pending |= age >= 5 or not sealed
        sell, reason = price(bar, False)
        if age == 1 and reason in ("locked_down", "sell"):
            out["blocked"] = (int(reason == "locked_down"), day)
        if age <= 3:
            if prev is None or not np.isfinite([prev.close, prev.up]).all():
                chain = None
            elif chain is not None:
                chain = chain and sealed
            if age == 3 and chain is not None:
                out["chain"] = (int(chain), future[1][0])
        prev = bar
        if sell is None:
            continue
        value = qty * sell * bar.adj / entry.adj
        net = (value - fee(value, False)) / cost - 1
        if pending and "hold" not in out:
            out["hold"] = (net, day)
            out["jackpot"] = (int(net >= 0.10), day)
        if age >= 5:
            out["day5"] = (net, day)
            break
    return out


def panel(src, end):
    a, _ = attach(read("boards", end, "20250201"), None)
    z = inputs(
        features(
            a,
            read("context", end, root=src),
            pd.read_parquet(CHIPS, filters=[("dt", "<", end)]),
        ),
        "chips",
    )
    days = sorted(read("cal", end).dt)
    nxt = {d: days[i + 1 : i + 16] for i, d in enumerate(days)}
    need = pd.DataFrame(
        [(r.ts_code, d) for r in z.itertuples() for d in nxt[r.dt]], columns=KEY
    ).drop_duplicates()
    with db() as c:
        c.register("need", need)
        for k in ("history", "snap"):
            c.read_parquet(str(STATE / (k + ".parquet"))).create_view(k)
        rows = c.execute(
            """select ts_code,dt,close,adj,up_limit,down_limit,
            cash35/nullif(vol35,0),lo35,hi35,n35 from need join history using(ts_code,dt)
            join snap using(ts_code,dt) where vol35>0 and hi35 is not null and lo35 is not null
            and up_limit is not null and down_limit is not null and adj is not null"""
        ).fetchall()
    market = {(k, d): Bar(*v) for k, d, *v in rows}
    records = []
    for r in z.itertuples():
        entry = Bar(
            r.final_px, r.adj, r.up_limit, r.down_limit, r.vw36, r.lo36, r.hi36, r.n36
        )
        obs = targets(entry, [(d, market.get((r.ts_code, d))) for d in nxt[r.dt]])
        records.append(
            {
                prefix + h: v
                for h, pair in obs.items()
                for prefix, v in zip(("y_", "date_"), pair)
            }
        )
    return z.join(pd.DataFrame(records, index=z.index))


def mature(z, h, cut):
    return z[
        (z.dt < cut) & (z["date_" + h].fillna("99999999") < cut) & z["y_" + h].notna()
    ]


def train(dest, end, modes):
    src = BASE / ("dev" if end == DEV else "validation")
    z = panel(src, end)
    read("context", end, START, root=src).to_parquet(
        dest / "context.parquet", index=False
    )
    raw = read("chips/scores", end, root=src)
    folder = dest / "models"
    folder.mkdir()
    logs = []
    cols = fields(False)["prior"] + COST
    for month, g in z[z.dt >= START].groupby(z.dt.str[:6]):
        cut = month + "01"
        for h in HEADS:
            tr = mature(z, h, cut)
            y = tr["y_" + h]
            binary = h in HEADS[2:]
            assert len(y) >= 300 and (not binary or y.nunique() == 2)
            fit_model(folder, month, h, tr, cols, y, binary)
            pred = score(folder, month, h, g)
            z.loc[g.index, h] = pred - y.mean() if binary else pred
            logs.append(
                dict(
                    month=month,
                    head=h,
                    n=len(y),
                    last=tr["date_" + h].max(),
                    mean=y.mean(),
                    positive=int((y > 0).sum()),
                    sha256=digest(folder / f"{month}_{h}.txt"),
                )
            )
    pd.DataFrame(logs).to_csv(dest / "folds.csv", index=False)
    pred = raw[KEY].merge(z[KEY + list(HEADS)], on=KEY, validate="1:1")
    assert pred.notna().all().all()
    pred.to_parquet(dest / "predictions.parquet", index=False)
    scores = dict(
        base=raw.p_prior,
        hold=pred.hold,
        day5=pred.day5,
        chain=pred.hold + 0.1 * pred.chain,
        jackpot=pred.hold + 0.1 * pred.jackpot,
        risk=pred.hold - 0.1 * pred.blocked,
    )
    for m in modes:
        (dest / m).mkdir()
        raw.assign(p_prior=scores[m].to_numpy()).to_parquet(
            dest / m / "scores.parquet", index=False
        )


def choose(df):
    x = df.pivot(index="name", columns="case", values="ret")
    delta = x - x.loc["Free_Max"]
    return (
        delta.loc[["test_" + m for m in MODES]]
        .min(axis=1)
        .idxmax()
        .removeprefix("test_")
    )


def phase(root, dev):
    dest = root / ("dev" if dev else "validation")
    lock = root / "lock.json"
    if dev:
        root.mkdir()
        modes = MODES
    else:
        data = json.loads(lock.read_text())
        table = root / "dev/audit.csv"
        if data != record(table, choose(pd.read_csv(table))):
            raise ValueError("development lock mismatch")
        modes = (data["winner"],)
    dest.mkdir()
    train(dest, DEV if dev else END, ("base", *modes))
    configs = {"Free_Max": ("base", *CFG), "Only23": ("off", *CFG)}
    configs.update({"test_" + m: (m, *CFG) for m in modes})
    df = run(dest, configs, dev)
    print(df[["name", "case", "ret", "dd", "buy1", "pnl1"]].to_string(index=False))
    if dev:
        winner = choose(pd.read_csv(dest / "audit.csv"))
        lock.write_text(json.dumps(record(dest / "audit.csv", winner), indent=2))


def record(table, winner):
    return dict(
        cut=DEV, winner=winner, audit=digest(table), script=digest(Path(__file__))
    )


if __name__ == "__main__":
    root, stage = sys.argv[1:]
    if stage not in ("dev", "validation"):
        raise ValueError(stage)
    phase(Path(root), stage == "dev")
