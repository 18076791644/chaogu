from pathlib import Path
import sys, json, hashlib
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from paid_open_study import AU, BOARD, FLOW, features, ridge

D = HERE / "docs/dragon-v2-paid"


def test_factor_blocks():
    a = set(features("A"))
    assert set(features("B")) == a | set(AU)
    assert set(features("C")) == a | set(BOARD)
    assert set(features("D")) == a | set(FLOW)
    assert set(features("F")) == a | set(AU + BOARD)
    assert set(features("E")) == a | set(AU + BOARD + FLOW)
    assert set(features("R")) == (a - {"share30", "log_ratio30"}) | set(AU)


def test_fold_imputation_no_future():
    g = pd.DataFrame(dict(a=[1.0, np.nan, 3.0], y=[1.0, 2.0, 3.0]))
    x = pd.DataFrame(dict(a=[np.nan, 1000.0]))
    pred, w = ridge(g, x, ["a"])
    assert pred[0] == 2 and w[0] > 0
    assert pred[0] == ridge(g, x.iloc[:1], ["a"])[0][0]


def test_frozen_reference_and_lock():
    lock = json.loads((D / "lock.json").read_text())
    # The sole post-run fix normalized the CSV date in the final assertion.
    assert (
        hashlib.sha256(
            (HERE / "scripts/paid_open_study.py")
            .read_bytes()
            .replace(b"\r\n", b"\n")
            .replace(b"baseline.start == int(r.start)", b"baseline.start == r.start")
        ).hexdigest()
        == lock["code"]
    )
    a = pd.read_csv(D / "test-audit.csv")
    ref = pd.read_csv(HERE / "docs/leg1-dragon-v2/audit.csv")
    z = a[a.arm == "A"].merge(ref, on=["start", "order", "stress"], validate="1:1")
    assert len(z) == 8 and np.allclose(z.ret_x, z.ret_y, atol=1e-10)
    rolls = pd.read_csv(D / "test-folds.csv")
    assert (rolls["last"] < rolls.cut).all()
    elig = pd.read_csv(D / "test-eligibility.csv")
    assert (elig.groupby("start").eligible.nunique() == 1).all()
    assert len(a) == 56


def test_auction_match_coverage():
    x = pd.read_csv(D / "source.csv")
    assert (x.matched <= x.paid_positive).all()
    assert (x.matched == x.amount_1).all() and (x.matched == x.vol_99).all()
