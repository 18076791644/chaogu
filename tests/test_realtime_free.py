from datetime import datetime
import pandas as pd
import pytest
from cloud import realtime_free as rt


def test_clock():
    assert len(set(rt.SLOTS)) == len(rt.SLOTS) == 254
    assert {
        "0915",
        "0925",
        "0931",
        "0932",
        "0935",
        "0945",
        "1130",
        "1300",
        "1500",
    } <= set(rt.SLOTS)
    assert "1200" not in rt.SLOTS


def test_actual_arrival_and_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "ROOT", tmp_path)
    at = datetime(2026, 12, 31, 9, 32, 7, tzinfo=rt.CN)
    items = [
        dict(ts_code=k, source="tencent", quote_time=t)
        for k, t in zip(
            "abcd",
            ["20261231093201", "20261231093127", "20261231093210", "20261230093207"],
        )
    ]
    args = (
        tmp_path / "20261231",
        "0932",
        list("abcde"),
        dict(rows=items, failed=1),
        at,
        at,
    )
    info = rt.save_snapshot(*args)
    assert info["fresh"] == 1 and info["missing"] == ["e"]
    with pytest.raises(FileExistsError):
        rt.save_snapshot(*args)
    dest = tmp_path / "pack"
    dest.mkdir()
    report = {}
    rt.include("20261231", dest, report)
    assert report["realtime"]["saved"] == 1 and "0935" in report["realtime"]["missing"]
    frame = pd.read_parquet(dest / "realtime_0932.parquet")
    assert frame.received_at.eq(at.isoformat()).all()
    assert frame.fresh.tolist() == [True, False, False, False, False]
