"""Portable frozen experiments. Never serve these retrospective inputs as live signals."""
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from dh.pulse import backtest as bt
from dh.sim.account import Bar


class Reads:
    """Keep only market inputs requested by the entire frozen experiment grid."""
    def __init__(self, source):
        self.source = source
        self.keys = set()

    def setdefault(self, key, default):
        return self.source.setdefault(key, default)

    def __setitem__(self, key, value):
        self.source[key] = value

    def get(self, key, default=None):
        self.keys.add(key)
        return self.source.get(key, default)


class Frozen(dict):
    def get(self, key, default=None):
        if key not in self:
            raise ValueError(f"Outside frozen input coverage: {key}")
        return self[key] if self[key] is not None else default


def encode(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(type(value))


def pack(release, target):
    env, base, opt, boards, starts, plans, more = bt.inputs(release)
    days, market, paths, risk, scores = env
    bars, minutes = Reads(market), Reads(paths)
    with TemporaryDirectory() as folder:
        # Discard all results. Only the feature and quote inputs travel.
        bt.run_suite(Path(folder), (days, bars, minutes, risk, scores),
                     base, opt, boards, starts, plans, more)
    data = dict(
        days=days, base=base, risk=risk, scores=list(scores.items()),
        roles=list(opt.roles.items()), breadth=opt.breadth,
        moving={d: sorted(set(codes) & {c for c, day in bars.keys if day == d})
                for d, codes in opt.moving.items()},
        boards=list(boards.items()), starts=sorted(starts),
        plans={k: v.to_dict("records") for k, v in plans.items()},
        market=[(k, vars(market[k]) if k in market else None) for k in sorted(bars.keys)],
        paths=[(k, [(int(t), r.close, r.high, r.low, r.amount, r.vol)
                    for t, r in paths[k].items()] if k in paths else None)
               for k in sorted(minutes.keys)],
    )
    with gzip.open(target, "wt", encoding="utf8", compresslevel=4) as out:
        json.dump(data, out, default=encode, separators=(",", ":"))


def pairs(items):
    return {tuple(k): value for k, value in items}


def verify(source, release):
    with gzip.open(source, "rt", encoding="utf8") as f:
        data = json.load(f)
    market = Frozen((tuple(k), Bar(**v) if v else None) for k, v in data["market"])
    paths = Frozen()
    for k, values in data["paths"]:
        paths[tuple(k)] = None if values is None else {
            t: SimpleNamespace(close=c, high=h, low=l, amount=a, vol=v)
            for t, c, h, l, a, v in values
        }
    env = data["days"], market, paths, data["risk"], pairs(data["scores"])
    opt = bt.Budget(pairs(data["roles"]), data["breadth"], {}, True, True, True,
                    budget=0.30, portion=0.20, moving=data["moving"])
    plans = {k: pd.DataFrame(v, columns=["dt", "ts_code", "decision", "pulse"])
             for k, v in data["plans"].items()}
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        bt.run_suite(dest, env, data["base"], opt, pairs(data["boards"]), data["starts"], plans)
        files = sorted(dest.glob("*.csv"))
        for file in files:
            expected = pd.read_csv(release / file.name)
            actual = pd.read_csv(file)
            pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-10)
        print("verified", len(files), "files", len(data["days"]), "sessions")


if __name__ == "__main__":
    action, path, release = sys.argv[1:]
    if action == "pack":
        pack(Path(release), path)
    elif action == "verify":
        verify(path, Path(release))
    else:
        raise ValueError(action)
