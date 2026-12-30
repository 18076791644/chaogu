import sys
from pathlib import Path
import duckdb as db, pandas as pd, numpy as np

d = Path("D:/vibecoding_project/p1/dragon_hunter_pc/data/derived")
b = Path("../audit_free/hold_free")
o = b.parent / "autopsy"
v = b.parent / "bridge"
base = o / "both"

from dh.research import breakout_v11 as br, four_models as fm
from dh.free_hold import fit

K = ["ts_code", "dt"]


def metrics(x, y, keys, cols, name):
    z = x.merge(y, on=keys, how="outer", indicator=True, validate="1:1")
    print(name, z._merge.value_counts())
    h = z[z._merge == "both"]
    rows = []
    for c in cols:
        a, b = h[c + "_x"].astype(float), h[c + "_y"].astype(float)
        rows.append(
            [
                name,
                c,
                len(x),
                len(y),
                len(h),
                sum(~np.isclose(a, b, atol=1e-9, rtol=1e-9, equal_nan=True)),
                (a - b).abs().max(),
            ]
        )
    return rows


def run():
    x = pd.read_parquet(d / "breakout_v11/training.parquet")
    y = (
        pd.concat([pd.read_parquet(v / f"state/b{t}.parquet") for t in [35, 45, 60]])
        .merge(pd.read_parquet(v / "state/targets.parquet"), on=K + ["decision"])
        .sort_values(["dt", "decision", "ts_code"])
    )
    y = y[y.dt >= "20250206"].reset_index(drop=True)
    diff = metrics(x, y, K + ["decision"], fit.BREAK[1:] + ["filled", "net"], "ten")
    cols = br.FIELDS
    print("old only", set(cols) - set(fit.BREAK))
    controls = [("off", x, fit.BREAK)]
    j = K + ["decision"]
    common = x.merge(y[j], on=j)
    controls.append(("common", common, fit.BREAK))
    for key, replace in [
        ("gap", ["gap", "advance"]),
        ("vr", ["vr", "surge", "abnormal"]),
        ("price", ["tight", "edge", "chg", "breakout_prev"]),
        ("size", ["circ_mv", "yesterday"]),
        ("target", ["known", "net", "filled"]),
    ]:
        common = common.drop(columns=replace).merge(y[j + replace], on=j)
        controls.append((key, common, fit.BREAK))
    for key, data, fields in controls + [("feb", y, fit.BREAK)]:
        if "--extend" in sys.argv:
            continue
        dst = v / key
        dst.mkdir(exist_ok=True)
        import inspect

        if "fields" in inspect.signature(br.walk).parameters:
            pred = br.walk(data, dst, fields=fields)
        else:
            from unittest.mock import patch

            with patch.object(br, "FIELDS", fields):
                pred = br.walk(data, dst)
        print(
            "maxdiff",
            (
                pred.reset_index(drop=True).score
                - pd.read_parquet(o / "cached/pred.parquet").score
            )
            .abs()
            .max(),
        )
        if key == "off":
            pd.testing.assert_frame_equal(
                pred.reset_index(drop=True),
                pd.read_parquet(o / "cached/pred.parquet"),
                check_exact=True,
            )
        print(key, len(pred))
    t = pd.read_parquet(d / "timing_v1/research_936.parquet").rename(
        columns={"buy_day": "dt"}
    )
    a, ex = fit.attach(pd.read_parquet(v / "state/boards.parquet"), fit.pool_rows())
    fit.labels(a, ex, v / "state")
    a = a[a.dt >= "20250201"].copy()
    ref = pd.read_parquet(o / "cached/first.parquet")
    diff += metrics(
        ref, a, K, fit.fields(True)["seal"] + ["seal", "break", "premium"], "first"
    )
    diff += metrics(
        t,
        a.rename(columns={"prior": "label"}),
        K,
        fit.fields(True)["prior"] + ["label"],
        "prior",
    )
    pd.DataFrame(
        diff, columns="model column old fresh common changed max_abs".split()
    ).to_csv(v / "features.csv", index=False)
    # Retrain on matching keys, then use full raw universe.
    changes = []
    for key, swap in [
        ("order", []),
        ("labels", []),
        ("amount", ["amount", "fd_ratio", "rel_turn"]),
        ("float", ["float_mv"]),
        ("turn", ["turnover_ratio"]),
        ("return20", ["ret20"]),
        ("rounding", ["pct_chg"]),
        ("returns", ["cnt_u_60d"]),
        ("cross", ["breadth", "mean_gain"]),
        ("features", fit.fields(True)["seal"] + ["from_open"]),
        ("keys", []),
    ]:
        changes += swap
        if "--extend" in sys.argv and key not in (
            "order",
            "float",
            "return20",
            "rounding",
            "cross",
        ):
            continue
        z = ref.merge(a[K], on=K, validate="1:1")
        q = t.merge(a[K], on=K, validate="1:1")
        for data, head in [(q, "prior"), (z, "seal")]:
            fresh = a.set_index(K).loc[pd.MultiIndex.from_frame(data[K])]
            for k in (
                ["prior", "known"]
                if head == "prior"
                else ["seal", "break", "premium", "nxt"]
            ):
                if key == "order":
                    continue
                data[dict(prior="label", nxt="next_day").get(k, k)] = fresh[k].values
            if key != "labels":
                for k in set(changes) & set(fit.fields(True)[head]):
                    data[k] = fresh[k].values
            if key == "keys":
                data.sort_values(["dt", "ts_code"], inplace=True)
        dst = v / key
        dst.mkdir(exist_ok=True)
        fm.train(
            q,
            "label",
            fit.fields(True)["prior"],
            "known",
            [],
            start="20250701",
            out=dst,
        )
        z = (
            z.drop(columns="prior_score")
            .merge(q[K + ["p_label"]], on=K)
            .rename(columns={"p_label": "p_prior"})
        )
        for k in ["seal", "break", "premium"]:
            fm.train(
                z,
                k,
                fit.fields(True)[k],
                "next_day" if k == "premium" else "dt",
                [],
                start="20250701",
                out=dst,
            )
        z[z.dt >= "20250701"].to_parquet(dst / "first.parquet")
        print(key, len(z))


if __name__ == "__main__":
    run()
