"""Tests for production daily signal CLI and position sizing / minefield veto."""

from types import SimpleNamespace
from dh.live.daily_signal import compute_position_size, veto_reasons, generate_daily_plan


def test_compute_position_size_with_dd_brake():
    qty_norm, cost_norm = compute_position_size(50000.0, 0.30, 10.0, drawdown=0.0)
    assert qty_norm == 1500 and cost_norm == 15000.0

    qty_half, _ = compute_position_size(50000.0, 0.30, 10.0, drawdown=-0.08)
    assert qty_half == 700  # 50000 * 0.30 * 0.50 = 7500 -> 700 shares

    qty_qtr, _ = compute_position_size(50000.0, 0.30, 10.0, drawdown=-0.12)
    assert qty_qtr == 300  # 50000 * 0.30 * 0.25 = 3750 -> 300 shares


def test_veto_reasons():
    clean_row = SimpleNamespace(
        in_alert=0, recent_high_shock=0, unlock_14d_ratio=0.0, recent_reduce=0, block_min_disc=0.0
    )
    assert veto_reasons(clean_row) == []

    bad_row = SimpleNamespace(
        in_alert=1, recent_high_shock=0, unlock_14d_ratio=3.5, recent_reduce=1, block_min_disc=-0.08
    )
    reasons = veto_reasons(bad_row)
    assert len(reasons) == 4


def test_generate_daily_plan_latest():
    p = generate_daily_plan(dt="20261225", capital=50000.0, drawdown=0.0)
    assert p.exists()
    txt = p.read_text(encoding="utf8")
    assert "猎龙台 V17 每日实盘执行单 · 20261225" in txt
    assert "大盘与快节奏情绪仪表盘" in txt
    assert "09:40 观察，仓位为零" in txt
    assert "捉妖榜仅供观察" in txt


def test_missing_risk_is_unknown():
    assert veto_reasons(SimpleNamespace(in_alert=float("nan"))) == ["风险数据缺失"]
