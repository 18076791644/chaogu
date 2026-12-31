"""Round 4. Change one Day5 score at a time, with fixed D116 execution."""

import json
import sys
from pathlib import Path

import pandas as pd
from dh.free_v3.model import (
    KEY,
    START,
    DEV,
    END,
    COST,
    KNOWN,
    fields,
    fit_model,
    score,
    read,
)
from dh.free_v3.replay import run, digest
from .prior import BASE, CFG, panel
from .ablation import develop, concentration

TOUCH = {"touch_" + h: h for h in KNOWN}
NEW = {"mix": "prior", "stability": "break", "gap": "premium"}
CONTROLS = ["Free_Max", "Day5"]


def make_labels(z):
    z = z.copy()
    z["failed"] = (1 - z.seal.astype(int)).where(z.day_high >= z.up_limit)
    z["higher"] = (z.premium > 0).where(z.premium.notna()).astype(float)
    z["lower"] = (z.premium <= -0.03).where(z.premium.notna()).astype(float)
    return z


def train(dest, end):
    src = BASE / dest.name
    hist = pd.read_parquet(
        BASE.parent / "leg1_r1" / dest.name / "path.parquet",
        columns=["ts_code", "prev", "locked_share", "tail_share"],
    )
    z = make_labels(
        panel(src, end).merge(hist, on=["ts_code", "prev"], how="left", validate="1:1")
    )
    assert (z.prev < z.dt).all() and z[
        ["locked_share", "tail_share"]
    ].notna().all().all()
    folder = dest / "models"
    folder.mkdir()
    logs = []
    for h in ("failed", "higher", "lower"):
        feature = "break" if h == "failed" else "premium"
        cols = fields(False)[feature] + COST
        if h == "failed":
            cols += ["locked_share", "tail_share"]
        known = KNOWN[feature]
        for month, g in z[z.dt >= START].groupby(z.dt.str[:6]):
            cut = month + "01"
            tr = z[(z.dt < cut) & (z[known].fillna("99999999") < cut) & z[h].notna()]
            y = tr[h]
            assert len(y) >= 300 and y.nunique() == 2 and tr[known].max() < cut
            fit_model(folder, month, h, tr, cols, y, True)
            z.loc[g.index, h + "_pred"] = score(folder, month, h, g)
            z.loc[g.index, h + "_ref"] = y.mean()
            logs.append(
                dict(
                    head=h,
                    cut=cut,
                    n=len(y),
                    last=tr[known].max(),
                    ref=y.mean(),
                    sha256=digest(folder / f"{month}_{h}.txt"),
                )
            )
    pd.DataFrame(logs).to_csv(dest / "folds.csv", index=False)
    return z.loc[
        z.dt >= START,
        KEY + [h + s for h in ("failed", "higher", "lower") for s in ("_pred", "_ref")],
    ]


def aligned(base, other):
    x = base[KEY].merge(other, on=KEY, how="left", validate="1:1")
    if len(x) != len(other) or x.isna().any().any():
        raise ValueError("inconsistent score observations")
    return x


def replace(name, day, short, touch, aux):
    if name == "Free_Max":
        return short.copy()
    out = day.copy()
    if name in TOUCH:
        col = "p_" + TOUCH[name]
        out[col] = touch[col]
    elif name == "mix":
        out["p_prior"] = (day.p_prior + short.p_prior) / 2
    elif name == "stability":
        pd.testing.assert_series_equal(aux.failed_ref, day.ref_break, check_names=False)
        out["p_break"] = aux.failed_pred
    elif name == "gap":
        out["p_premium"] = day.p_premium + 0.03 * (
            (aux.higher_pred - aux.higher_ref) - (aux.lower_pred - aux.lower_ref)
        )
    elif name != "Day5":
        raise ValueError(name)
    return out


def prepare(dest, names):
    end = DEV if dest.name == "dev" else END
    src = BASE.parent / "leg1_r3" / dest.name
    read("context", end, START, root=src).to_parquet(
        dest / "context.parquet", index=False
    )
    day = read("Day5_chips/scores", end, root=src).reset_index(drop=True)
    short = aligned(day, read("Max_chips/scores", end, root=src))
    touch = aligned(day, read("Day5_both/scores", end, root=src))
    aux = aligned(day, train(dest, end))
    for name in names:
        out = replace(name, day, short, touch, aux)
        folder = dest / ("scores_" + name)
        folder.mkdir()
        out.to_parquet(folder / "scores.parquet", index=False)
    return {name: ("scores_" + name, *CFG) for name in names}


def choose(df, group):
    x = df[df.name.isin(group)].copy()
    for name in group:
        if sorted(x.loc[x.name == name, "case"]) != ["normal", "stress"]:
            raise ValueError("missing case")
    rank = x.groupby("name")[["closed", "without_best", "ret", "dd"]].min()
    rank["enough"] = rank.closed >= 3
    return rank.sort_values(
        ["enough", "without_best", "ret", "dd"], ascending=False
    ).index[0]


def record(dest):
    df = pd.read_csv(dest / "audit.csv")
    return dict(
        cut=DEV,
        picks=[choose(df, g) for g in (TOUCH, NEW)],
        script=digest(Path(__file__)),
        audit=digest(dest / "audit.csv"),
        folds=digest(dest / "folds.csv"),
    )


def main(root, stage):
    dest = root / stage
    lock = root / "lock.json"
    if stage == "dev":
        root.mkdir()
        names = CONTROLS + list(TOUCH) + list(NEW)
    elif stage == "validation":
        data = record(root / "dev")
        if data != json.loads(lock.read_text()):
            raise ValueError("development lock mismatch")
        names = CONTROLS + data["picks"]
    else:
        raise ValueError(stage)
    dest.mkdir()
    configs = prepare(dest, names)
    if stage == "dev":
        df = develop(dest, configs)
        df.to_csv(dest / "audit.csv", index=False)
        lock.write_text(json.dumps(record(dest), indent=2))
    else:
        folds = pd.read_csv(dest / "folds.csv")
        pd.testing.assert_frame_equal(
            folds[folds.cut < 20260101].reset_index(drop=True),
            pd.read_csv(root / "dev/folds.csv"),
            check_exact=True,
        )
        df = run(dest, configs, False)
        stats = []
        for r in df.itertuples():
            file = r.case + "_orders.csv"
            t = pd.read_csv(dest / r.name / file)
            if r.name in CONTROLS:
                prev = "run_" + ("Max" if r.name == "Free_Max" else "Day5") + "_chips"
                origin = BASE.parent / "leg1_r3" / stage / prev
                for f in [file, r.case + "_nav.csv"]:
                    pd.testing.assert_frame_equal(
                        pd.read_csv(dest / r.name / f),
                        pd.read_csv(origin / f),
                        check_exact=True,
                    )
            stats.append(concentration(t))
        df = pd.concat([df, pd.DataFrame(stats)], axis=1)
        df.to_csv(dest / "results.csv", index=False)
    print(
        df[
            ["name", "case", "ret", "dd", "buy1", "wins", "pnl1", "without_best"]
        ].to_string(index=False)
    )
    print(lock.read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
