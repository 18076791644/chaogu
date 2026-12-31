"""Post-lock diagnostic only. Compare break probabilities on identical observations."""

import sys
from pathlib import Path
import pandas as pd
from dh.free_v3.model import read, KEY, END, DEV


def report(dest):
    a = read("scores_Day5/scores", END, root=dest)
    b = read("scores_touch_break/scores", END, root=dest)
    obs = read("boards", END, columns=KEY + ["seal", "day_high", "up_limit"])
    x = a.merge(
        b[KEY + ["p_break"]].rename(columns={"p_break": "new"}), on=KEY, validate="1:1"
    ).merge(obs, on=KEY, validate="1:1")
    assert len(x) == len(a) == len(b)
    x = x[x.day_high >= x.up_limit].copy()
    x["loss"] = 1 - x.seal.astype(int)
    x["eligible"] = (
        (x.p_prior > 0.002)
        & (x.p_premium > 0.002)
        & (x.p_seal > x.ref_seal)
        & (x.gain >= 0.08 - 1e-10)
    )
    rows = []
    for period, t in [("dev", x[x.dt <= DEV]), ("2026", x[x.dt > DEV])]:
        for sample, g in [("touched", t), ("other_filters", t[t.eligible])]:
            for name, p in [("Day5", g.p_break), ("touch_break", g.new)]:
                keep = p < g.ref_break
                rows.append(
                    dict(
                        period=period,
                        sample=sample,
                        name=name,
                        n=len(g),
                        brier=((g.loss - p) ** 2).mean(),
                        passed=int(keep.sum()),
                        failed=int(g.loc[keep, "loss"].sum()),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    dest = Path(sys.argv[1]) / "validation"
    df = report(dest)
    df.to_csv(dest / "break.csv", index=False)
    print(df.to_string(index=False))
