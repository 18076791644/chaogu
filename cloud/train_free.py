"""Train the audited lite specification on the PC only."""

import sys
from pathlib import Path
import pandas as pd
from dh.pulse import signals as s


def train(cache, out):
    out.mkdir(parents=True, exist_ok=False)
    for minute in (35, 40):
        x = pd.read_parquet(cache / f"pool{minute}.parquet")
        x["chg5"] = x.a5
        x["chg15"] = x.a15
        x["peer"] = x["peer_edge"] = float("nan")
        x["crowd"] &= x.chg5.gt(0) & x.boards.gt(0)
        x["returning"] &= x.chg15.gt(0)
        train = x[x[s.TRACKS].any(axis=1) & x.net.notna() & x.maturity.notna()]
        cols = [k for k in s.BASE if k not in ("flow", "heat")] + s.AUCTION
        for name, model in s.fit(train, cols).items():
            model.save_model(str(out / f"live_{minute}_{name}.txt"))
        (out / f"cutoff_{minute}").write_text(train.maturity.max())
        print(minute, len(train), train.maturity.max())


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]))
