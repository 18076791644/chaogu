from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dh.research.leader_v12 import follow


def test_trailing_exit_uses_previous_close_and_persists():
    days = ["1", "2", "3", "4"]
    market = {
        ("X", d): SimpleNamespace(close=px, adj=1)
        for d, px in zip(days, [10, 12, 10.9, 20])
    }
    clock = follow(days, {"ma5": set()}, "runnerma5", market)
    position = dict(qty=100, adj=1, cost=1000)
    assert clock("X", "2", 1, position, None, {}, False) is None
    assert clock("X", "3", 2, position, None, {}, True) == 0
    assert clock("X", "4", 3, position, None, {}, False) == 31


def test_board_exit():
    clock = follow(["1", "2"], {}, "seal", {})
    assert clock("X", "2", 1, {}, None, {}, True) == 0
    assert clock("X", "2", 1, {}, None, {}, False) == 31
