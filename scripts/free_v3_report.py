"""Read completed ledgers only. No model code imports this report."""

from pathlib import Path
import pandas as pd
import numpy as np

root = Path("../audit_free")
v2 = root / "bridge/state"
v3 = root / "free_v3/validation"
paid = root / "autopsy/full"
rows = []


def add(name, df, path, feeds):
    nav = pd.read_csv(path)
    assert len(nav) == 364 and nav.day.is_monotonic_increasing
    n = df.loc["normal"]
    assert abs(nav.equity.iloc[-1] - 50000 * (1 + n.ret)) < 1e-6
    assert abs(sum(n[f"pnl{i}"] for i in range(1, 4)) - 50000 * n.ret) < 1e-6
    rows.append(
        dict(
            version=name,
            ret=n.ret,
            dd=n.dd,
            ratio=n.ret / abs(n.dd),
            stress=df.loc["stress", "ret"],
            omit5=df.loc["omit5", "ret"],
            h2=nav.loc[nav.day <= 20251231, "equity"].iloc[-1] / 50000 - 1,
            restart2026=df.loc["restart2026", "ret"],
            **{
                k: n[k]
                for i in range(1, 4)
                for k in [f"attempt{i}", f"buy{i}", f"pnl{i}"]
            },
            fees=n.fees,
            feeds=feeds,
        )
    )


def summary(folder):
    return pd.read_csv(folder / "summary.csv").set_index(["strategy", "condition"])


s = summary(paid)
p = s.loc["hold"].copy()
p.loc["omit5"] = s.loc[("baseline", "omit5")]
p.loc["restart2026"] = summary(paid / "restart2026").loc[("hold", "normal")]
orders = pd.read_csv(paid / "hold_normal_orders.csv")
buys = orders[orders.side == "buy"].copy()
buys["leg"] = np.where(buys.source == "base", 1, np.where(buys["first"] == 36, 2, 3))
assert len(buys) == 228 and buys.qty.gt(0).sum() == 129
for i, g in buys.groupby("leg"):
    sold = orders[orders.side == "sell"].merge(
        g[["entry", "code"]], on=["entry", "code"], validate="m:1"
    )
    p.loc["normal", [f"attempt{i}", f"buy{i}", f"pnl{i}"]] = [
        len(g),
        g.qty.gt(0).sum(),
        sold.pnl.sum(),
    ]
add("满配", p, paid / "hold_normal_nav.csv", "P")
add(
    "去三组评分",
    pd.read_csv("docs/bridge-results.csv").set_index(["step", "case"]).loc["A00"],
    root / "bridge/A00_normal_nav.csv",
    "A",
)
for folder, key, names in [
    (v2, "source", {"V2 确认": "policy_breakout_0_1", "V2 分腿": "policy_feb_1_1"}),
    (v3, "name", {x: x for x in ("Free_Balanced", "Free_Max", "Only23")}),
]:
    audit = pd.read_csv(folder / "audit.csv").set_index([key, "case"])
    for name, tag in names.items():
        add(name, audit.loc[tag], folder / tag / "normal_nav.csv", "F")
df = pd.DataFrame(rows)
for col in df.filter(regex="^(attempt|buy)").columns:
    df[col] = df[col].astype(int)
df.to_csv("docs/free-vs-paid-final.csv", index=False)
print(df.to_string(index=False))
for r in rows:
    nums = [
        r[k] * 100
        for k in ("ret", "dd", "ratio", "stress", "omit5", "h2", "restart2026")
    ]
    nums[2] /= 100
    legs = [
        f"{int(r[f'attempt{i}'])}/{int(r[f'buy{i}'])}/{r[f'pnl{i}']:.2f}"
        for i in range(1, 4)
    ]
    print(
        "|"
        + "|".join(
            [
                r["version"],
                *[f"{v:.2f}" for v in nums],
                *legs,
                f"{r['fees']:.2f}",
                r["feeds"],
            ]
        )
        + "|"
    )
