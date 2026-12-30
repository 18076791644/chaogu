"""One-way comparisons after locking. Never supply these keys to training."""

from pathlib import Path
import pandas as pd

r = Path("../audit_free")
root = r / "leg1_r1"
v = root / "validation"
v3 = r / "free_v3/validation"
t = pd.read_csv(root / "paid/full/normal.csv", dtype={"entry": str})
out = (
    t[(t.side == "sell") & (t.leg == 1)]
    .groupby(["entry", "code"])
    .pnl.sum()
    .reset_index()
    .rename(columns={"entry": "dt", "code": "ts_code"})
)
assert len(out) == 28
keys = ["dt", "ts_code"]
for tag, folder, score, plan, tight in [
    ("max", v3, "chips", "Free_Max", True),
    ("trial", v, "round_cost", "challenger", False),
]:
    a = pd.read_parquet(folder / score / "scores.parquet")
    a["prior_fail"] = a.p_prior.le(0.002 if tight else 0)
    a["premium_fail"] = a.p_premium.le(0.002 if tight else 0)
    a["seal_fail"] = a.p_seal.le(a.ref_seal)
    a["break_fail"] = a.p_break.ge(a.ref_break)
    flags = ["prior_fail", "premium_fail", "seal_fail", "break_fail"]
    ok = a[~a[flags].any(axis=1)].sort_values(
        ["dt", "p_prior", "ts_code"], ascending=[True, False, True]
    )
    a.loc[ok.index, "place"] = ok.groupby("dt").cumcount() + 1
    s = a.set_index(keys)
    planframe = pd.read_parquet(folder / plan / "plan.parquet")
    planned = set(planframe[planframe.decision == 0].set_index(keys).index)
    orders = pd.read_csv(folder / plan / "normal_orders.csv", dtype={"entry": str})
    orders = orders[(orders.side == "buy") & (orders.leg == 1)].set_index(
        ["entry", "code"]
    )

    def why(k):
        if k not in s.index:
            return "missing"
        z = s.loc[k]
        failed = [f for f in flags if z[f]]
        if failed:
            return "+".join(failed)
        if z.place > 5:
            return "rank"
        if z.gain < (0.08 if tight else 0.07) - 1e-10:
            return "gain"
        if k not in planned:
            return "trap"
        if k not in orders.index:
            return "no_order"
        row = orders.loc[k]
        return "filled" if row.qty > 0 else row.status

    out[tag] = [why(k) for k in out.set_index(keys).index]
    out = out.join(
        s[
            [
                "p_prior",
                "p_premium",
                "p_seal",
                "ref_seal",
                "p_break",
                "ref_break",
                "gain",
                "place",
            ]
        ].add_prefix(tag + "_"),
        on=keys,
    )
    print(tag, out[tag].value_counts())
print(
    out.nlargest(5, "pnl")[
        keys + ["pnl", "max", "trial", "max_p_prior", "trial_p_prior"]
    ].to_string(index=False)
)
out.to_csv("docs/leg1-trace.csv", index=False)
orig = pd.read_parquet(r / "autopsy/cached/first.parquet")
orig = orig.merge(
    pd.read_parquet(r / "bridge/state/cal.parquet")[["dt", "prev"]], on="dt"
)
x = orig.merge(
    pd.read_parquet(v / "path.parquet"), on=["ts_code", "prev"], validate="1:1"
)
assert len(x) == len(orig)
for a, b in [
    ("first_time_min", "first_touch"),
    ("open_times", "reopen"),
    ("fd_ratio", "locked_share"),
    ("auc_ratio", "opening_share"),
]:
    err = (x[a] - x[b]).abs()
    print(
        a,
        b,
        len(x),
        x[a].corr(x[b], method="spearman"),
        err.median(),
        err.le(1).mean(),
        err.eq(0).mean(),
    )
