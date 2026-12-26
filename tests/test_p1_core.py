# -*- coding: utf-8 -*-
"""L0/L1 基础单测：D:\\conda\\python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dh.data.limit_events import hms_minutes_from_open, hms_text, hms_to_sec  # noqa: E402
from dh.regime.engine import STATE_POSITION_CAP, classify_state  # noqa: E402


def test_hms_parse():
    assert hms_to_sec("92500") == 9 * 3600 + 25 * 60
    assert hms_to_sec("100000") == 10 * 3600
    assert hms_to_sec("09:35:00") == 9 * 3600 + 35 * 60
    assert hms_text("92500") == "09:25:00"
    assert hms_minutes_from_open("93500") == 5.0
    assert hms_minutes_from_open("92500") == -5.0
    assert hms_to_sec(None) is None
    assert hms_to_sec("nan") is None


def test_classify_state_extremes():
    # 冰点：温度 <= 33 且非高位暴跌
    assert classify_state(10, 12, 0.4, 2, -2, -1, 5, 20, 30) == "冰点"
    # 高位暴跌 -> 退潮（如高潮次日崩盘）
    assert classify_state(31.3, 91.4, 0.55, 14, -4.5, -3, 352, 46, 776) == "退潮"
    # 主升：温度 >= 70、封板率 >= 65%、昨涨停溢价 >= 0
    assert classify_state(80, 70, 0.8, 6, 3, 2, 0, 100, 60) == "主升"
    # 分歧：高位（连板 >= 4）但封板率掉下来
    assert classify_state(60, 70, 0.5, 5, -1, 1, 3, 70, 90) == "分歧"
    # 退潮：昨涨停溢价负且温度下行
    assert classify_state(40, 50, 0.5, 3, -2, -1, 3, 40, 60) == "退潮"
    # 修复：中低温度但回升
    assert classify_state(45, 40, 0.6, 3, 1, 1, 0, 50, 45) == "修复"


def test_state_caps():
    assert STATE_POSITION_CAP["退潮"] == 0.0
    assert STATE_POSITION_CAP["主升"] == 0.8
