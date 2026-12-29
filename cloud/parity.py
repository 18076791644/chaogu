"""Offline equivalence test only. Does not publish rankings or notify."""

import sys
from state import HOME, configure

if __name__ == "__main__" and sys.argv[1] == "cloud":
    configure()
from dh.pulse import service, forward, panel
import pandas as pd
from pathlib import Path
import tempfile


def check(mode, base, dt):
    folder = base / dt
    folder.mkdir(parents=True, exist_ok=True)
    dest = service.current()
    with tempfile.TemporaryDirectory() as tmp:
        forward.ROOT = Path(tmp)
        prior = forward.prepare(dt).sort_values("ts_code").reset_index(drop=True)
    reference = folder / "prior.parquet"
    if mode == "pc":
        prior.to_parquet(reference)
        with forward.connect(2) as c:
            panel.prior(c, dt, dt)
            auc, _ = forward.morning(c, dt)
            auc.to_parquet(folder / "auc.parquet")
            for m in [35, 40]:
                raw = panel.historic(c, dt, dt, m)
                quotes = raw[
                    ["ts_code", "cash", "px", "open", "pre_close", "up_limit"]
                ].copy()
                # Minute bars lack the ask. Never infer tradability in this replay.
                quotes["ask1"] = quotes["ask1_vol"] = 0.0
                quotes.to_parquet(folder / f"q{m}.parquet")
    elif mode == "cloud":
        pd.testing.assert_frame_equal(
            prior, pd.read_parquet(reference), check_exact=False, rtol=1e-12, atol=1e-12
        )
    else:
        raise ValueError(mode)
    auc = pd.read_parquet(folder / "auc.parquet")
    # Synthetic date for equivalence only. Training includes these dates.
    prior["dt"] = auc["dt"] = "20990105"
    for m in [35, 40]:
        q = pd.read_parquet(folder / f"q{m}.parquet")
        rows, mood = forward.score(dest, prior, q, auc, m)
        if rows.empty:
            raise AssertionError("No candidates")
        cols = [
            "ts_code",
            "rank",
            "score",
            "quality",
            "tracks",
            "warnings",
            "quote_ok",
        ] + ["est_" + k for k in forward.signals.TARGETS]
        pred = rows[cols].reset_index(drop=True)
        ref = folder / f"pc{m}.parquet"
        if mode == "pc":
            pred.to_parquet(ref)
        else:
            expected = pd.read_parquet(ref)
            for col in pred:
                if pred[col].dtype.kind == "f":
                    pd.testing.assert_series_equal(
                        pred[col], expected[col], check_exact=False, atol=1e-14, rtol=0
                    )
                else:
                    pd.testing.assert_series_equal(pred[col], expected[col], check_exact=True)
        print(mode, dt, m, len(prior), len(pred), "ok", flush=True)


if __name__ == "__main__":
    for date in sys.argv[3:]:
        check(sys.argv[1], Path(sys.argv[2]), forward.monitor.date_key(date))
