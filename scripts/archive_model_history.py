"""Export training metadata only. No imports of research modules, no user files or weights."""

import argparse, json
import csv
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT.parent / "audit_free"

FOLDS = [
    "autopsy/full/early_folds",
    "autopsy/full/exit/folds",
    "autopsy/full/leader_folds",
    "autopsy/full/folds",
    "hold_free/qq/folds",
    "hold_free/em/folds",
    "hold_free/breakout/folds",
    "route_b/base/qq/folds",
    "route_b/base/breakout/folds",
    "route_b/first/folds",
    "route_b/ridge",
    "bridge/state/qq/folds",
    "bridge/state/breakout/folds",
    "bridge/state/feb/folds",
    "bridge/state/ridge",
    "free_v3/dev/folds",
    "free_v3/validation/folds",
    "leg1_r1/paid/folds",
    "leg1_r1/dev/folds",
    "leg1_r1/validation/folds",
    "leg1_r1/hybrid/folds",
]
FOLDS += ["hold_free/breakout_neutral/folds"] + [
    "bridge/" + x + "/folds"
    for x in "check common feb flow gap off price size target vr".split()
]
EXTRA = [
    "lite-models",
    "refit",
    "newfit/fit",
    "newfit/relative/fit",
    "newfit/leaders/fit",
    "autopsy/cached",
    "bridge/em",
    "bridge/exit_qq",
    "bridge/keys",
    "bridge/order",
    "bridge/labels",
    "bridge/amount",
    "bridge/float",
    "bridge/turn",
    "bridge/return20",
    "bridge/rounding",
    "bridge/returns",
    "bridge/cross",
    "bridge/features",
    "bridge/common",
    "bridge/gap",
    "bridge/vr",
    "bridge/price",
    "bridge/size",
    "bridge/target",
    "bridge/feb",
]
PARAMS = "objective num_iterations learning_rate num_leaves min_data_in_leaf max_depth lambda_l1 lambda_l2 seed deterministic feature_fraction bagging_fraction".split()


def export(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))


def folds():
    records = []
    for stem in FOLDS:
        with (LOCAL / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):

                def pick(*keys):
                    return next((row[k] for k in keys if row.get(k)), "")

                month = pick("month")
                boundary = pick("cut", "cutoff", "start") or month + "01"
                last = pick("last", "last_label", "latest")
                n = pick("n", "train")
                if (
                    not re.fullmatch("[0-9]{8}", boundary)
                    or (last and not last < boundary)
                    or (not last and n != "0")
                ):
                    raise ValueError((stem, row))
                records.append(
                    dict(
                        source=stem + ".csv",
                        variant=pick("case", "mode"),
                        head=pick("target", "head")
                        or {
                            "autopsy/full/leader_folds": "ridge",
                            "autopsy/full/folds": "breakout",
                            "autopsy/full/exit/folds": "exit",
                        }.get(stem, "breakout" if "start" in row else "ridge"),
                        period=pick("period", "month", "quarter", "q"),
                        n=n,
                        last_known=last,
                        boundary=boundary,
                        boundary_type=(
                            "prediction_start" if "start" in row else "training_cut"
                        ),
                        test=pick("test"),
                        reference=pick("ref"),
                    )
                )
    for folder in ["newfit/fit", "newfit/relative/fit", "newfit/leaders/fit"]:
        file = folder + "/folds.json"
        for row in json.loads((LOCAL / file).read_text()):
            last = row.get("last", row.get("last_label"))
            limit = row.get("boundary", row["cut"])
            assert int(last) < int(limit)
            records.append(
                dict(
                    source=file,
                    variant="",
                    head="joint",
                    period=row["cut"],
                    n=row.get("n", row.get("train")),
                    last_known=last,
                    boundary=limit,
                    boundary_type=(
                        "session_index" if "boundary" in row else "training_cut"
                    ),
                    test=row.get("test", ""),
                    reference="",
                )
            )
    export("folds.csv", records)
    coefs = []
    for stem in ["autopsy/full/leader_folds", "route_b/ridge", "bridge/state/ridge"]:
        with (LOCAL / (stem + ".csv")).open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                for term, weight in row.items():
                    if term not in (
                        "quarter",
                        "cutoff",
                        "latest",
                        "n",
                        "q",
                        "cut",
                        "last",
                    ):
                        coefs.append(
                            dict(
                                source=stem + ".csv",
                                period=row.get("quarter", row.get("q")),
                                term=term,
                                weight=float(weight),
                            )
                        )
    export("ridge.csv", coefs)


def models():
    rows = []
    recipes = {}
    roots = {
        str(Path(s).parent).replace("\\", "/")
        for s in FOLDS
        if not s.endswith("/ridge")
    } | set(EXTRA)
    for folder in sorted(roots):
        pattern = "**/*.txt" if folder.startswith(("leg1_r1/", "free_v3/")) else "*.txt"
        for p in sorted((LOCAL / folder).glob(pattern)):
            if not re.fullmatch(
                r"(?:live_(?:35|40)_[a-z_]+|20\d{2}(?:Q[1-4]|\d{2,4})_[a-zA-Z0-9_]+|[a-z_]+_last_fold)\.txt",
                p.name,
            ):
                continue
            raw = p.read_bytes()
            if not raw.startswith(b"tree"):
                continue
            text = raw.decode()
            params = dict(re.findall(r"^\[([a-z0-9_]+): ([^\]]*)\]$", text, re.M))
            recipe = {k: params.get(k, "") for k in PARAMS}
            recipe["features"] = (
                re.search(r"^feature_names=(.+)$", text, re.M).group(1).strip()
            )
            tag = hashlib.sha256(repr(tuple(recipe.values())).encode()).hexdigest()[:16]
            recipes[tag] = dict(recipe=tag, **recipe)
            rows.append(
                dict(
                    artifact=p.relative_to(LOCAL).as_posix(),
                    recipe=tag,
                    trees=text.count("\nTree="),
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
    export("recipes.csv", list(recipes.values()))
    export(
        "models.csv",
        sorted({r["artifact"]: r for r in rows}.values(), key=lambda r: r["artifact"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="new empty destination")
    OUT = parser.parse_args().output
    OUT.mkdir(parents=True, exist_ok=False)
    folds()
    models()

