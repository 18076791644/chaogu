# -*- coding: utf-8 -*-
"""妖股连板段抽取单测。"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dh.research.recall_test import extract_monster_streaks  # noqa: E402


def test_extract_monster_streaks():
    data = [
        ("000001.SZ", "20200102", 1), ("000001.SZ", "20200103", 2),
        ("000001.SZ", "20200106", 3), ("000001.SZ", "20200107", 4),
        ("000002.SZ", "20200102", 1), ("000002.SZ", "20200103", 2),
        ("000003.SZ", "20191225", 1), ("000003.SZ", "20191226", 2),
        ("000003.SZ", "20191227", 3), ("000003.SZ", "20191230", 4),
        ("000004.SZ", "20200102", 1), ("000004.SZ", "20200103", 2),
        ("000004.SZ", "20200106", 1), ("000004.SZ", "20200107", 2),
        ("000004.SZ", "20200108", 3),
    ]
    u = pd.DataFrame(data, columns=["ts_code", "trade_date", "limit_times"])
    u["name"] = "X"
    u["market"] = "主板"
    res = extract_monster_streaks(u)
    assert len(res) == 1
    row = res.iloc[0]
    assert row["ts_code"] == "000001.SZ"
    assert row["max_boards"] == 4
    assert row["start_date"] == "20200102"
