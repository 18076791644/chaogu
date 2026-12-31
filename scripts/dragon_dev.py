"""Only the sentiment + 3% execution cells determine the unique winner."""

import sys, hashlib, json, re
from pathlib import Path
import pandas as pd
from dragon_data import ROOT, LOCK
from dragon_rules import NAMES, OBS, SEED, pick, setup, report


def choose(d):
    x = d[(d.gate == "sentiment") & (~d.legacy)]
    worst = x.pivot(index="name", columns="stress", values="ret").min(axis=1)
    return max(NAMES, key=lambda k: worst[k])


def run():
    assert not (ROOT / "lock.json").exists()
    e, z = setup(False)
    rows = []
    plans = []
    for name in NAMES:
        for gate in ["sentiment", "index"]:
            p, g = pick(z[OBS, 0], name, gate)
            plans.append(
                p[["ts_code", "dt", "minute", "score"]].assign(name=name, gate=gate)
            )
            for legacy in (False, True):
                for stress in (False, True):
                    nav, o = e.run(list(p.itertuples()), stress, legacy=legacy)
                    rows.append(
                        dict(
                            name=name,
                            gate=gate,
                            legacy=legacy,
                            stress=stress,
                            days=len(p),
                            pool=len(g),
                            **report(nav, o),
                        )
                    )
                    pd.DataFrame(o).to_csv(
                        ROOT / "dev" / f"{name}_{gate}_{int(legacy)}_{int(stress)}.csv",
                        index=False,
                    )
    pd.concat(plans).to_csv(ROOT / "plans.csv", index=False, lineterminator="\n")
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "dev.csv", index=False, lineterminator="\n")
    print(
        d[~d.legacy][
            [
                "name",
                "gate",
                "stress",
                "ret",
                "fills",
                "closed",
                "locked",
                "win_rate",
                "payoff",
                "open_end",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(choose(d))


def hashes():
    h = {}
    for p in sorted(Path(__file__).parent.glob("dragon_*.py")):
        text = p.read_text(encoding="utf-8-sig")
        banned = r"(?i)(derived|cyq_|moneyflow|limit_list_d|index_member_all|auction|hf_|margin|kpl_|ths_hot|dc_hot|adj_factor|l2\.parquet|qq/exit|leg1_r[0-9])"
        assert not re.search(
            banned,
            "\n".join(
                t for t in text.splitlines() if not t.strip().startswith("banned")
            ),
        ), p
        h[p.name] = hashlib.sha256(text.encode()).hexdigest()
    for f in [
        "clock.txt",
        "profile.csv",
        "dev.csv",
        "plans.csv",
        "files.txt",
        "dev/folds.csv",
        "dev/panel32.parquet",
    ]:
        h[f] = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
    return h


def lock():
    d = pd.read_csv(ROOT / "dev.csv")
    digests = hashes()
    with (ROOT / "lock.json").open("x", newline="\n") as f:
        json.dump(
            dict(
                cut=LOCK,
                winner=choose(d),
                seed=SEED,
                clock=OBS,
                hashes=digests,
                selection="maximize min normal and stress; declared order breaks ties; sentiment, sweep, solo",
                diagnostic="31/32/33 x -0.5/0/+0.5pp, 500 same-day random draws; no reselection",
            ),
            f,
            indent=2,
        )


def verify():
    r = json.loads((ROOT / "lock.json").read_text())
    assert r["hashes"] == hashes() and r["winner"] == choose(
        pd.read_csv(ROOT / "dev.csv")
    )
    return r["winner"]


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        run()
    elif sys.argv[1] == "lock":
        lock()
