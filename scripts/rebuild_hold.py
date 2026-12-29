"""Rebuild signals from archived feature panels. Read reference fills only after simulation."""

import sys
from pathlib import Path
import pandas as pd
from dh.research import selection as s, four_models as fm, active_rotation as v8
from dh.research import (
    breakout_v11 as v11,
    multisource as v9,
    integrated as ig,
    portfolio as pf,
)
from dh.pulse import backtest as bt, service

KEY = ["ts_code", "dt"]


def rebuild(dest):
    dest.mkdir(parents=True, exist_ok=True)
    from dh.data.duck import connect

    panel = pd.read_parquet(fm.OUT / "entry_eval.parquet")
    z = s.scored_entries(panel, dest, refit_all=True)
    fields = ["prior_score", "p_seal", "p_break", "p_premium"]
    pd.testing.assert_frame_equal(
        z.query("dt >= '20260101'").set_index(KEY)[fields].sort_index(),
        panel.query("dt >= '20260101'").set_index(KEY)[fields].sort_index(),
    )
    base = s.strength_filter(z, fm.selections(z, "20250701")["combined"])
    print("base", sum(map(len, base.values())))
    z.to_parquet(dest / "scored.parquet")
    flags = v8.regimes()
    x = pd.read_parquet(ig.OUT / "observe.parquet")
    days = pf.calendar()
    with connect(3) as c:
        y = v9.labels(c, x, days)
    learned, coeff = v9.expanding(x.merge(y, on=KEY, validate="1:1"), days)
    pd.testing.assert_series_equal(
        learned.reset_index(drop=True),
        x.learned.reset_index(drop=True),
        check_names=False,
    )
    coeff.to_csv(dest / "leader_folds.csv", index=False)
    x = ig.grade(x.assign(learned=learned.to_numpy()))
    x.to_parquet(dest / "morning.parquet")
    morning = v9.select9(v8.gate(x, flags), "learned", 0.2)
    orig = v8.gate(v8.select(v8.features(), "surge"), flags)[KEY].assign(decision=35)
    pred = v11.walk(pd.read_parquet(v11.OUT / "training.parquet"), dest)
    pd.testing.assert_frame_equal(
        pred.reset_index(drop=True),
        pd.read_parquet(v11.OUT / "pred.parquet").reset_index(drop=True),
    )
    late = v11.plans(pred, orig, flags)["late60"].query("decision==60")
    growth = pd.concat([morning[KEY].assign(decision=35), late]).drop_duplicates("dt")
    plan = ig.plans(x, growth)["confirmation20"]
    market = pd.read_parquet(ig.OUT / "market.parquet")
    plan = plan[plan.dt.isin(market[market.breadth_median >= 0.2].dt)]
    print("extra", plan.shape)
    plan.to_csv(dest / "extra.csv", index=False)
    from dh.research import sell_open

    exit_dir = dest / "exit"
    exit_dir.mkdir(exist_ok=True)
    preds = sell_open.forecast(
        sell_open.panel(days, sell_open.sentiment(days)), exit_dir
    )
    env, base, b, _ = pf.prepare(base, preds)
    v11.extend(env, [plan])
    budget = bt.Budget(
        b.roles,
        b.breadth,
        {},
        True,
        True,
        True,
        budget=0.30,
        portion=0.20,
        moving=v8.stops(),
    )
    bt.run_suite(
        dest,
        env,
        base,
        budget,
        *bt.events(env[0]),
        {"baseline": plan.assign(pulse=False)},
    )
    for mode in ("normal", "stress"):
        for kind in ("orders", "nav"):
            file = f"hold_{mode}_{kind}.csv"
            pd.testing.assert_frame_equal(
                pd.read_csv(dest / file),
                pd.read_csv(service.current() / file),
                atol=1e-7,
                rtol=1e-10,
            )
            print("matched", file)
    restart = dest / "restart2026"
    restart.mkdir(exist_ok=True)
    sessions = [d for d in env[0] if d >= "20260101"]
    bt.run_suite(
        restart,
        (sessions, *env[1:]),
        {d: base.get(d, []) for d in sessions},
        budget,
        *bt.events(sessions),
        {"baseline": plan[plan.dt.isin(sessions)].assign(pulse=False)},
    )


def explain(dest):
    """Join decision-time evidence after replay, never feed outcomes into selection."""
    import ast
    import json

    z = pd.read_parquet(dest / "scored.parquet")
    prior = fm.selections(z, "20250701")["combined"]
    core = z.set_index(KEY)
    morning = pd.read_parquet(dest / "morning.parquet")
    morning["blend"] = ig.blended(morning)
    morning = morning.set_index(KEY)
    late = pd.read_parquet(dest / "pred.parquet").query("decision==60").set_index(KEY)
    breadth = pd.read_parquet(ig.OUT / "market.parquet").set_index("dt").breadth_median
    orders = pd.read_csv(
        dest / "hold_normal_orders.csv", dtype={"entry": str, "day": str}
    )
    result = []
    for r in orders[orders.side.eq("buy")].itertuples():
        key = r.code, r.entry
        if r.source == "base":
            a = core.loc[key]
            title = "基础强势"
            why = (
                f"涨幅 {a.gain:.2%} ≥ 7%。封板预测 {a.p_seal:.2%} > {a.ref_seal:.2%}，"
                f"炸板预测 {a.p_break:.2%} < {a.ref_break:.2%}，溢价预测 {a.p_premium:.3%}。"
                f"先验分 {a.prior_score:.5f}，通过模型过滤后排第 {prior[r.entry].index(r.code)+1}，取前五再筛涨幅。"
            )
        elif r.first == 36:
            a = morning.loc[key]
            title = "早盘综合"
            auc = f"{a.auction_score:.3f}" if a.auction_ok else "缺失按中性 0.5"
            why = (
                f"涨幅 {a.gain:.2%}。早盘池内基础分 {a.score:.3f} × 80% ＋ 确认分 {a.confirmation:.3f} × 20% "
                f"＝ {a.blend:.3f}，取首位再排雷。确认项含竞价（{auc}）、财务、筹码、资金、行业、资本与关注度。"
            )
        else:
            a = late.loc[key]
            title = "十点突破"
            why = (
                f"动量通过。涨幅 {a.gain:.2%} 在 2%～4%，异常量比 {a.abnormal:.2f} ≥ 1.5，"
                f"回撤 {a.retreat:.2%} ≥ −1%，边际 {a.edge:.4f} ≥ 0，斜率 {a.slope:.2%} ≥ 0.3%，"
                f"距离 {a.distance:.2%} < 2%。按得分 {a.score:.4f} 选优后排雷。"
            )
        if r.source != "base":
            why += f" 前一交易日市场广度 {breadth.loc[r.entry]:.2%} ≥ 20%。"
        exits = orders[
            (orders.side == "sell")
            & (orders.entry == r.entry)
            & (orders.code == r.code)
            & orders.qty.gt(0)
        ]

        def fills(row):
            if not row.qty > 0:
                return ""
            return "、".join(
                f"{9+m//60:02}:{m%60:02} {q}股 × {px:.2f}"
                for m, q, px in ast.literal_eval(row.detail)
            )

        result.append(
            dict(
                day=r.entry,
                code=r.code,
                time="09:35" if r.first == 36 else "10:00",
                title=title,
                why=why,
                status=r.status,
                buy=fills(r),
                exits=[e.day + " " + fills(e) for e in exits.itertuples()],
                pnl=round(float(exits.pnl.sum()), 2) if r.qty > 0 else None,
            )
        )
    assert sum(bool(t["buy"]) for t in result) == 129 and len(result) == 228
    (dest / "hold_trace.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]))
    explain(Path(sys.argv[1]))
