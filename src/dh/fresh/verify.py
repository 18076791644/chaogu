"""Replay a complete cross-section per fold from saved feature panels."""

from pathlib import Path
import sys, json
import duckdb
import lightgbm as lgb
import numpy as np
from .fit import CUTS, FEATURES
from .relative import COLS


def audit(root):
    with duckdb.connect() as c:
        c.execute("set threads=4")
        for name, targets in [
            ("", ["edge", "downside", "hold"]),
            ("relative", ["alpha", "downside", "hold"]),
            ("leaders", ["prob", "up", "rest", "downside", "hold"]),
        ]:
            folder = root / name / "fit"
            cols = COLS if name else FEATURES
            raw = (
                root / "relative" / "data*.parquet" if name else root / "panel*.parquet"
            )
            c.read_parquet(str(raw)).create_view("inputs", replace=True)
            folds = json.loads((folder / "folds.json").read_text())
            assert all(
                r["last"] < r["boundary"] if name else r["last_label"] < r["cut"]
                for r in folds
            )
            count = 0
            for cut in CUTS[:-1]:
                c.read_parquet(str(folder / f"scores_{cut}.parquet")).create_view(
                    "scores", replace=True
                )
                day = c.execute(
                    "select distinct dt from scores order by dt limit 1 offset 10"
                ).fetchone()[0]
                x = c.execute(
                    "select * from inputs where dt=? order by slot,ts_code", [day]
                ).df()
                z = c.execute(
                    "select * from scores where dt=? order by slot,ts_code", [day]
                ).df()
                assert x[["slot", "ts_code"]].equals(z[["slot", "ts_code"]])
                assert x.slot.nunique() == 4
                for k in targets:
                    m = lgb.Booster(model_file=str(folder / f"{cut}_{k}.txt"))
                    assert m.feature_name() == cols
                    np.testing.assert_allclose(
                        m.predict(x[cols], num_threads=4), z[k], rtol=0, atol=1e-12
                    )
                count += len(x)
            print(name or "first", count, "verified")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
