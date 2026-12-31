"""Lock development results before opening holdout."""

import sys, json, hashlib, re
from pathlib import Path
import pandas as pd
from dv2_fit import ROOT, SEED, NAMES, pick, setup
from dragon_account import report
from dragon_data import LOCK, ROOT as V1


def dev():
    assert not (ROOT / "lock.json").exists()
    engine, scores = setup(False)
    rows = []
    for name in NAMES:
        p, g, h = pick(scores, name)
        p.to_parquet(ROOT / "dev" / f"{name}.parquet", index=False)
        for stress in [False, True]:
            nav, o = engine.run(list(p.itertuples()), stress)
            rows.append(
                dict(
                    name=name,
                    stress=stress,
                    pool=len(g),
                    positive=len(h),
                    **report(nav, o),
                )
            )
            pd.DataFrame(o).to_csv(
                ROOT / "dev" / f"{name}_{int(stress)}.csv", index=False
            )
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "dev.csv", index=False)
    print(
        df[["name", "stress", "ret", "signals", "fills", "dd"]]
        .round(5)
        .to_string(index=False)
    )


def choose(df):
    m = df.pivot(index="name", columns="stress", values="ret").reindex(NAMES)
    assert m.shape == (4, 2) and not m.isna().any().any()
    return m.min(axis=1).idxmax()


def hashes():
    scripts = Path(__file__).parent
    files = (
        list(scripts.glob("dv2_*.py"))
        + [
            scripts / f"dragon_{k}.py"
            for k in ["data", "panel", "account", "accept", "sim", "fill", "rules"]
        ]
        + [scripts / "low_engine.py"]
    )
    h = {}
    for f in files:
        text = f.read_text(encoding="utf-8-sig")
        if f.name == "low_engine.py":
            import inspect
            from low_engine import fixed_plan

            text = inspect.getsource(fixed_plan)
        banned = r"(?i)(derived|cyq_|moneyflow|limit_list_d|index_member_all|stk_auction|hf_|margin|kpl_|ths_hot|dc_hot|adj_factor|l2\.parquet|qq/exit|leg1_r[0-9])"
        assert not re.search(
            banned,
            "\n".join(
                s
                for s in text.splitlines()
                if not s.strip().replace(" ", "").startswith("banned=")
            ),
        ), f
        h[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    for f in [V1 / "files.txt", ROOT / "dev.csv", *sorted((ROOT / "dev").glob("*"))]:
        h[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return h


def verify():
    r = json.loads((ROOT / "lock.json").read_text())
    assert r["hashes"] == hashes() and r["winner"] == choose(
        pd.read_csv(ROOT / "dev.csv")
    )
    return r["winner"]


def lock():
    winner = choose(pd.read_csv(ROOT / "dev.csv"))
    r = dict(
        cut=LOCK,
        winner=winner,
        hashes=hashes(),
        seed=SEED,
        alpha=100,
        selection="maximize min(normal,stress), declared order ties",
        names=NAMES,
        grid="symmetric gap expansion -0.005/0/0.005; pred -0.0025/0/0.0025; plateau requires all nine positive under both costs in both samples",
        placebo="500 without replacement each pool, same dates and counts, independent account; require both one-sided p<0.05 in each sample",
    )
    with (ROOT / "lock.json").open("x") as f:
        json.dump(r, f, indent=2)
    print(verify())


if __name__ == "__main__":
    {"dev": dev, "lock": lock}[sys.argv[1]]()
