"""Free research only. Keep V3 split gates, extra legs and five-day veto fixed."""

import json, sys, shutil
from pathlib import Path
import pandas as pd
from dh.free_hold.fit import attach, labels, fields, fit_model, score, KEY, START
from dh.free_v3.model import CHIPS, STATE, COST, KNOWN, DEV, END, read
from dh.free_v3.replay import run, digest
from .path import db, summarize

BLOCKS = dict(
    touch=["first_touch"],
    close=["first_close"],
    reopen=["first_touch", "reopen"],
    persistence=["first_touch", "reopen", "locked_share", "tail_share"],
    opening=["first_touch", "reopen", "locked_share", "tail_share", "opening_share"],
    cost=["first_touch", "reopen", "locked_share", "tail_share"] + COST,
)
MODES = {
    base + "_" + k: cols for base in ("raw", "round") for k, cols in BLOCKS.items()
}


def train(root, phase, modes):
    dest = root / phase
    dest.mkdir()
    end = DEV if phase == "dev" else END
    shutil.copyfile(
        root.parent / "free_v3" / phase / "context.parquet", dest / "context.parquet"
    )
    with db() as c:
        c.read_parquet(str(root / "minutes/*.parquet")).create_view("ticks")
        hist = summarize(c, end)
    hist.to_parquet(dest / "path.parquet", index=False)
    a, ex = attach(read("boards", end, "20250201"), None)
    labels(a, ex, STATE)
    x = a.merge(hist, on=["ts_code", "prev"], how="left", validate="1:1")
    chips = pd.read_parquet(
        CHIPS, columns=KEY + COST, filters=[("dt", "<", end)]
    ).rename(columns={"dt": "prev"})
    x = x.merge(chips, on=["ts_code", "prev"], how="left", validate="1:1")
    assert (x.prev < x.dt).all()
    print("coverage", len(x), x.first_touch.count(), flush=True)
    logs = []
    for mode in modes:
        folder = dest / mode
        folder.mkdir()
        z = x.copy()
        if mode.startswith("round_"):
            for col in ["turnover_ratio", "pct_chg"]:
                z[col] = z[col].round(2)
            z["float_mv"] = (z.float_mv / 1e6).round() * 1e6
        for head, known in KNOWN.items():
            cols = MODES[mode] + fields(False)[head]
            for month, g in z[z.dt >= START].groupby(z.dt.str[:6]):
                cut = month + "01"
                tr = z[
                    (z.dt < cut) & (z[known].fillna("99999999") < cut) & z[head].notna()
                ]
                assert len(tr) >= 300 and tr[known].max() < cut
                fit_model(
                    folder, month, head, tr, cols, tr[head], head in ("seal", "break")
                )
                z.loc[g.index, "p_" + head] = score(folder, month, head, g)
                z.loc[g.index, "ref_" + head] = tr[head].mean()
                logs.append(
                    dict(
                        mode=mode,
                        head=head,
                        cut=cut,
                        last=tr[known].max(),
                        n=len(tr),
                        ref=tr[head].mean(),
                    )
                )
        z.loc[
            z.dt >= START,
            KEY + ["gain"] + [p + k for k in KNOWN for p in ("p_", "ref_")],
        ].to_parquet(folder / "scores.parquet", index=False)
        print(mode, flush=True)
    pd.DataFrame(logs).to_csv(dest / "folds.csv", index=False)


def choose(df):
    n = df[df.case == "normal"].set_index("name")
    s = df[df.case == "stress"].set_index("name")
    z = n.loc[n.index.isin(MODES) & n.buy1.ge(6)].copy()
    z["floor"] = z.pnl1.combine(s.pnl1.reindex(z.index), min)
    return z.sort_values(
        ["floor", "ret", "name"], ascending=[False, False, True]
    ).index[0]


def main(root, phase):
    dev = phase == "dev"
    lock = root / "lock.json"
    if dev:
        modes = list(MODES)
    else:
        assert phase == "validation"
        record = json.loads(lock.read_text())
        p = root / "dev/audit.csv"
        assert (
            digest(p) == record["digest"] and choose(pd.read_csv(p)) == record["winner"]
        )
        modes = [record["winner"]]
    train(root, phase, modes)
    configs = {k: (k, False, True, "trap") for k in modes + ["off", "original"]}
    if not dev:
        configs["challenger"] = configs.pop(modes[0])
    result = run(root / phase, configs, dev)
    if dev:
        with lock.open("x") as f:
            json.dump(
                dict(winner=choose(result), digest=digest(root / "dev/audit.csv")), f
            )
    print(result[["name", "case", "ret", "dd", "buy1", "pnl1"]].to_string(index=False))
    print(lock.read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
