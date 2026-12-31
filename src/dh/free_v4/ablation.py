"""Round 3: paired first-board feature ablations for D116 and Day5."""

import json
import sys
from pathlib import Path
import pandas as pd
from dh.free_hold.fit import labels
from dh.free_v3.model import (
    KEY,
    STATE,
    START,
    DEV,
    END,
    COST,
    KNOWN,
    read,
    fields,
    fit_model,
    score,
    attach,
)
from dh.free_v3.replay import assemble, simulate, run, digest
from .prior import panel, BASE, CFG

EXTRAS = {
    "chips": COST,
    "plain": [],
    "touch": ["first_touch"],
    "both": COST + ["first_touch"],
}
FAMILIES = {"Max": "prior", "Day5": "day5"}


def add_touch(z, hist):
    out = z.merge(
        hist[["ts_code", "prev", "first_touch"]],
        on=["ts_code", "prev"],
        how="left",
        validate="1:1",
    )
    if not (out.prev < out.dt).all():
        raise ValueError("nonhistorical feature")
    return out


def train(dest, modes):
    stage = dest.name
    end = DEV if stage == "dev" else END
    src = BASE / stage
    read("context", end, START, root=src).to_parquet(
        dest / "context.parquet", index=False
    )
    hist = pd.read_parquet(BASE.parent / "leg1_r1" / stage / "path.parquet")
    z = add_touch(panel(src, end), hist)
    a, x = attach(read("boards", end, "20250201"), None)
    labels(a, x, STATE)
    cols = ["prior", "known", "seal", "break", "premium", "nxt"]
    z = z.drop(columns=cols, errors="ignore").merge(
        a[KEY + cols], on=KEY, validate="1:1", how="left"
    )
    z["day5"] = z.y_day5
    print("touch", z.first_touch.count(), len(z), flush=True)
    logs = []
    configs = {}
    for mode in sorted(set(modes.values())):
        folder = dest / mode
        folder.mkdir()
        targets = {FAMILIES[k.split("_")[0]] for k, v in modes.items() if v == mode}
        heads = dict(KNOWN, day5="date_day5")
        for head, known in heads.items():
            if head in FAMILIES.values() and head not in targets:
                continue
            features = fields(False)["prior" if head == "day5" else head] + EXTRAS[mode]
            for month, g in z[z.dt >= START].groupby(z.dt.str[:6]):
                cut = month + "01"
                tr = z[
                    (z.dt < cut) & (z[known].fillna("99999999") < cut) & z[head].notna()
                ]
                assert len(tr) >= 300 and tr[known].max() < cut
                fit_model(
                    folder,
                    month,
                    head,
                    tr,
                    features,
                    tr[head],
                    head in ("seal", "break"),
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
                        sha256=digest(folder / f"{month}_{head}.txt"),
                    )
                )
        for name, v in modes.items():
            if mode != v:
                continue
            target = FAMILIES[name.split("_")[0]]
            out = z.loc[z.dt >= START, KEY + ["gain"]].copy()
            for h in KNOWN:
                for prefix in ("p_", "ref_"):
                    out[prefix + h] = z.loc[
                        out.index, prefix + (target if h == "prior" else h)
                    ]
            if mode == "chips":
                ref = read("chips/scores", end, root=src)
                if target == "day5":
                    ref = read("day5/scores", end, root=BASE.parent / "leg1_r2" / stage)
                keys = KEY + [
                    "gain",
                    "p_prior",
                    "p_seal",
                    "p_break",
                    "p_premium",
                    "ref_seal",
                    "ref_break",
                    "ref_premium",
                ]
                pd.testing.assert_frame_equal(
                    out[keys].reset_index(drop=True),
                    ref[keys].reset_index(drop=True),
                    check_exact=True,
                )
            (dest / name).mkdir()
            out.to_parquet(dest / name / "scores.parquet", index=False)
            configs["run_" + name] = (name, *CFG)
    pd.DataFrame(logs).to_csv(dest / "folds.csv", index=False)
    return configs


def concentration(t):
    leg = t[(t.leg == 1) & (t.side == "sell")].groupby(["entry", "code"]).pnl.sum()
    best = max(0.0, leg.max()) if len(leg) else 0.0
    return dict(
        closed=len(leg),
        wins=int((leg > 0).sum()),
        best=best,
        without_best=leg.sum() - best,
    )


def develop(dest, configs):
    days, plans, args = assemble(dest, DEV, configs)
    rows = []
    for name, p in plans.items():
        for case in ("normal", "stress"):
            info, _, t = simulate(days, plan=p, stress=case == "stress", **args)
            assert not info["stale"] and days[-1] == DEV
            rows.append(dict(name=name, case=case, **info, **concentration(t)))
    return pd.DataFrame(rows)


def choose(df):
    picks = {}
    for family in FAMILIES:
        names = ["run_" + family + "_" + m for m in EXTRAS if m != "chips"]
        groups = df[df.name.isin(names)].groupby("name")
        ranks = groups[["closed", "without_best", "ret"]].min()
        ranks["eligible"] = ranks.closed >= 3
        name = ranks.sort_values(
            ["eligible", "without_best", "ret"], ascending=False
        ).index[0]
        picks[name.removeprefix("run_")] = name.split("_")[-1]
    return picks


def lock(dest):
    table = dest / "audit.csv"
    return dict(
        cut=DEV,
        script=digest(Path(__file__)),
        audit=digest(table),
        folds=digest(dest / "folds.csv"),
        picks=choose(pd.read_csv(table)),
    )


def main(root, stage):
    dest = root / stage
    record = root / "lock.json"
    if stage == "dev":
        root.mkdir()
        modes = {k + "_" + m: m for k in FAMILIES for m in EXTRAS}
    elif stage == "validation":
        data = lock(root / "dev")
        if data != json.loads(record.read_text()):
            raise ValueError("invalid development lock")
        modes = {k + "_chips": "chips" for k in FAMILIES}
        modes.update(data["picks"])
    else:
        raise ValueError(stage)
    dest.mkdir()
    configs = train(dest, modes)
    if stage == "dev":
        df = develop(dest, configs)
        df.to_csv(dest / "audit.csv", index=False)
        record.write_text(json.dumps(lock(dest), indent=2))
    else:
        df = run(dest, configs, False)
        stats = [
            concentration(pd.read_csv(dest / r.name / (r.case + "_orders.csv")))
            for r in df.itertuples()
        ]
        df = pd.concat([df, pd.DataFrame(stats)], axis=1)
        df.to_csv(dest / "results.csv", index=False)
    print(
        df[
            ["name", "case", "ret", "dd", "buy1", "pnl1", "wins", "without_best"]
        ].to_string(index=False)
    )
    print(record.read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
