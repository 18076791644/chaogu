# -*- coding: utf-8 -*-
"""免费日增量同步的字段映射单测。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dh.live.free_daily import _hms, _pool_rows, _up_stat, em_ts_code  # noqa: E402


def test_em_ts_code():
    assert em_ts_code("600000") == "600000.SH"
    assert em_ts_code("688981") == "688981.SH"
    assert em_ts_code("000001") == "000001.SZ"
    assert em_ts_code("300750") == "300750.SZ"
    assert em_ts_code("920992") == "920992.BJ"
    assert em_ts_code("830799") == "830799.BJ"
    assert em_ts_code("430047") == "430047.BJ"


def test_hms():
    assert _hms(92500) == "92500"
    assert _hms("150000") == "150000"
    assert _hms(0) is None
    assert _hms(None) is None


def test_up_stat():
    assert _up_stat({"days": 4, "ct": 4}) == "4/4"
    assert _up_stat({"days": 5, "ct": 4}) == "4/5"
    assert _up_stat(None) is None


def test_pool_rows_zt():
    pool = [{
        "c": "002101", "m": 0, "n": "广东鸿图", "p": 10660, "zdp": 10.01, "amount": 155753814,
        "ltsz": 7059182041.0, "tshare": 7065693265.0, "hs": 2.21, "lbc": 4,
        "fbt": 92500, "lbt": 92500, "fund": 219323274, "zbc": 0, "hybk": "汽车零部",
        "zttj": {"days": 4, "ct": 4},
    }]
    rows = _pool_rows(pool, "20261225", "U")
    r = rows[0]
    assert r["ts_code"] == "002101.SZ"
    assert r["limit"] == "U"
    assert r["close"] == 10.66
    assert r["limit_times"] == 4
    assert r["first_time"] == "92500"
    assert r["fd_amount"] == 219323274
    assert r["up_stat"] == "4/4"
    assert r["open_times"] == 0
