import hashlib
import io
import json
import tarfile

import pytest

from cloud.free_archive import CLOCK, decode
from scripts.free_sync import verify

DAY = "20261231"
CODE = "000001.SZ"


def inputs():
    bars = [[DAY + t, 10, 11, 12, 9, 5] for t in CLOCK]
    flow = {
        "date": DAY,
        "data": [f"{t} 11 5 {(i+1)*5000}" for i, t in enumerate(CLOCK)],
    }
    return bars, flow


def test_volume_amount_and_sessions():
    rows = decode(DAY, CODE, *inputs(), 11)
    assert len(rows) == 241
    assert rows[0][1].endswith("09:30:00")
    assert rows[121][1].endswith("13:01:00")
    assert rows[-1][6:] == (500, 5000)


def test_missing_kline_keeps_gap():
    bars, flow = inputs()
    del bars[5]
    rows = decode(DAY, CODE, bars, flow, 11)
    assert len(rows) == 240
    assert rows[5][1].endswith("09:36:00")
    assert rows[5][-1] == 5000


def test_missing_flow_never_combines_two_minutes():
    bars, flow = inputs()
    del flow["data"][1]
    rows = decode(DAY, CODE, bars, flow, 11)
    assert len(rows) == 239 and rows[1][-1] == 5000


def test_stale_and_invalid_rejected():
    bars, flow = inputs()
    with pytest.raises(ValueError):
        decode("20261230", CODE, bars, flow, 11)
    with pytest.raises(ValueError):
        decode(DAY, CODE, bars, flow, 12)
    with pytest.raises(ValueError):
        decode(DAY, CODE, bars[:-1], flow, 11)
    bars[1][3] = 5
    with pytest.raises(ValueError):
        decode(DAY, CODE, bars, flow, 11)


@pytest.mark.parametrize("name", ["manifest.json", "../manifest.json"])
def test_checksum_and_tar_members(tmp_path, name):
    path = tmp_path / "day.tar"
    with tarfile.open(path, "w") as tar:
        data = json.dumps(dict(day=DAY, rows=100)).encode()
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        verify(path, DAY, "0" * 64)
    if name.startswith(".."):
        with pytest.raises(ValueError):
            verify(path, DAY, digest)
    else:
        assert verify(path, DAY, digest)["rows"] == 100
        with pytest.raises(ValueError):
            verify(path, "20261230", digest)
