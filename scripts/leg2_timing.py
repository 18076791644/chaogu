"""Follow-up timing diagnostics after the four anchor clocks."""

import sys
from pathlib import Path
import pandas as pd
from leg2_panel import generate
from leg2_placebo import (
    ranked,
    KEY,
    assemble,
    CONTROL,
    END,
    settings,
    RULES,
    replay_complete,
    veto,
)


def run(out):
    generate(out, (34, 36, 37, 39))
    chosen = {}

    def prep(cfg, a, best, b, flags, events, cal, ctx):
        valid = flags.index[flags.confirm & flags.groups.ge(0.2)]
        for t in range(33, 41):
            p = pd.read_parquet(out / f"pool{t}.parquet")
            x = ranked(p[p.dt.isin(valid)], "total", 1).copy()
            x["decision"] = t
            y = veto(x, events, cal)
            chosen[t] = y.loc[~y.trap.fillna(True), KEY + ["decision"]]
        return pd.concat(chosen.values()).drop_duplicates(KEY)

    days, _, args = assemble(
        CONTROL / "validation", END, {"all": ("frozen", False)}, policy=prep
    )
    base = chosen[35]
    rows = []
    for t, p in chosen.items():
        same = len(p.merge(base, on=KEY))
        for mode, plan in [("rescore", p), ("fixed35", base.assign(decision=t))]:
            if mode == "fixed35" and t < 35:
                continue
            for case in ["normal", "stress"]:
                info, _, _ = replay_complete(
                    days, settings(args, RULES["strict"]), plan, case == "stress", ()
                )
                rows.append(
                    dict(
                        minute=t,
                        mode=mode,
                        case=case,
                        same35=same if mode == "rescore" else len(base),
                        **info,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "timing.csv", index=False)
    print(df.pivot(index="minute", columns=["mode", "case"], values="ret").round(5))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
