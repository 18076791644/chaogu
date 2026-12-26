# -*- coding: utf-8 -*-
"""基础单测：D:\\conda\\python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dh.live import quotes  # noqa: E402
from dh.live.auction_recorder import build_schedule  # noqa: E402

TENCENT_SAMPLE = (
    'v_sh600000="1~浦发银行~600000~10.90~10.81~10.83~401138~244239~156898~10.90~1886~10.89~1246~'
    '10.88~1029~10.87~1172~10.86~706~10.91~104~10.92~419~10.93~1018~10.94~563~10.95~2574~~'
    '20261225161455~0.09~0.83~11.00~10.81~10.90/401138/438503617~401138~43850~0.12~7.01~~'
    '11.00~10.81~1.76~3630.34~3630.34~0.48~11.89~9.73~0.74~1361~10.93~6.71~7.26~~~-0.16~'
    '43850.3617~27.6860~254~   A~GP-A~-9.32~4.71~3.85~6.17~0.50~12.06~8.07~5.01~3.32~21.11~'
    '33305838300~33305838300~12.70~10.89~33305838300~~~-3.96~-0.09~~CNY~0~___D__F__N~11.00~-18297~";'
)

SINA_SAMPLE = (
    'var hq_str_sh600000="浦发银行,10.830,10.810,10.900,11.000,10.810,10.900,10.910,40113771,'
    '438503617.000,188590,10.900,124600,10.890,102900,10.880,117200,10.870,70600,10.860,10400,'
    '10.910,41900,10.920,101800,10.930,56300,10.940,257400,10.950,2026-12-25,15:34:58,00,'
    'D|25400|276860.00";'
)


def test_ts_code_roundtrip():
    assert quotes.ts_to_prefixed("600000.SH") == "sh600000"
    assert quotes.ts_to_prefixed("000001.SZ") == "sz000001"
    assert quotes.prefixed_to_ts("sh600000") == "600000.SH"
    assert quotes.prefixed_to_ts("SZ000001") == "000001.SZ"


def test_parse_tencent_sample():
    rows = quotes.parse_tencent(TENCENT_SAMPLE)
    assert len(rows) == 1
    r = rows[0]
    assert r["ts_code"] == "600000.SH"
    assert r["name"] == "浦发银行"
    assert r["price"] == 10.90
    assert r["prev_close"] == 10.81
    assert r["open"] == 10.83
    assert r["volume"] == 401138
    assert r["bid1"] == 10.90 and r["bid1_vol"] == 1886
    assert r["ask1"] == 10.91 and r["ask1_vol"] == 104
    assert r["limit_up"] == 11.89 and r["limit_down"] == 9.73
    assert r["quote_time"] == "20261225161455"


def test_parse_sina_sample():
    rows = quotes.parse_sina(SINA_SAMPLE)
    assert len(rows) == 1
    r = rows[0]
    assert r["ts_code"] == "600000.SH"
    assert r["price"] == 10.90
    assert r["bid1"] == 10.90 and r["bid1_vol"] == 188590
    assert r["ask1"] == 10.91 and r["ask1_vol"] == 10400


def test_schedule_shape():
    s = build_schedule("20261228")
    labels = [x.strftime("%H:%M:%S") for x in s]
    assert labels[0] == "09:15:00"
    assert labels[-1] == "09:25:06"
    assert len(s) == 10 + 24 + 20 + 4
    assert labels[:3] == ["09:15:00", "09:15:30", "09:16:00"]
    assert "09:24:00" in labels and "09:24:57" in labels and "09:25:00" in labels
