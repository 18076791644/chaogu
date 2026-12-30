from pathlib import Path
import duckdb as db, pandas as pd, numpy as np

d = Path("D:/vibecoding_project/p1/dragon_hunter_pc/data/derived")
b = Path("../audit_free/hold_free")
o = b.parent / "autopsy"

import shutil, sys
from dh.free_hold import fit, features, account, rules
from dh.free_hold.source import db as connect
from dh.free_hold.account import KEY


def prepare(out, industry):
    out.mkdir(parents=True, exist_ok=False)
    for k in ("bars", "snap", "cal", "execution66", "raw"):
        shutil.copyfile(b / f"{k}.parquet", out / f"{k}.parquet")
    shutil.copyfile(b / "index.parquet", out / "index.parquet")
    if industry:
        with connect() as c:
            c.read_parquet(str(b / "raw.parquet")).create_view("r")
            c.execute(
                """copy (select r.* exclude(sector),j.l2_name sector from r left join 'E:/tigerboard_data/clean/index_member_all.parquet' j on r.ts_code=j.ts_code and j.in_date<=r.dt and (j.out_date is null or j.out_date>r.dt)
   qualify row_number() over(partition by r.ts_code,r.dt order by j.in_date desc,j.l2_code)=1 order by r.dt,r.ts_code) to ? (format parquet)""",
                [str(out / "raw.parquet")],
            )
        features.prepare_panels(out)
        fit.quarterly(out)
    else:
        for k in ["history", "morning", "boards"]:
            shutil.copyfile(b / f"{k}.parquet", out / f"{k}.parquet")
        (out / "breakout").mkdir()
        shutil.copyfile(b / "breakout/ten.parquet", out / "breakout/ten.parquet")


def retrain(out, name, mode):
    folder = out / name
    folder.mkdir(exist_ok=True)
    for k in ["exit", "mood"]:
        shutil.copyfile(b / name / f"{k}.parquet", folder / f"{k}.parquet")
    if mode == "industry":
        shutil.copyfile(b / name / "first.parquet", folder / "first.parquet")
        return
    pool = fit.pool_rows() if name == "em" else None
    a, x = fit.attach(pd.read_parquet(b / "boards.parquet"), pool)
    fit.labels(a, x, b)
    ref = pd.read_parquet(d / "timing_v1/research_936.parquet")
    keys = set(zip(ref.ts_code, ref.buy_day))
    same = pd.Series([(r.ts_code, r.dt) in keys for r in a.itertuples()], index=a.index)
    logs = []
    for k, cols in fit.fields(pool is not None).items():
        if k == "exit":
            continue
        known = {"prior": "known", "seal": "dt", "break": "dt"}.get(k, "nxt")
        for month, g in a[a.dt >= fit.START].groupby(a.dt.str[:6]):
            cut = month + "01"
            ok = (a.dt < cut) & (a[known].fillna("99999999") < cut) & a[k].notna()
            tr = a[ok & (same if mode == "match" else a.dt.ge("20250201"))]
            assert tr[known].max() < cut
            fit.fit_model(folder, month, k, tr, cols, tr[k], k in ("seal", "break"))
            a.loc[g.index, "p_" + k] = fit.score(folder, month, k, g)
            a.loc[g.index, "ref_" + k] = tr[k].mean()
            logs.append(
                dict(
                    period=month,
                    head=k,
                    n=len(tr),
                    last=tr[known].max(),
                    base=ok.sum(),
                    aligned=(ok & same).sum(),
                )
            )
    pd.DataFrame(logs).to_csv(folder / "folds.csv", index=False)
    a[a.dt >= fit.START].to_parquet(folder / "first.parquet", index=False)


def controls():
    for mode in ["feb", "industry", "match"]:
        out = o / mode
        if not out.exists():
            prepare(out, mode == "industry")
        for name in ["qq", "em"]:
            retrain(out, name, mode)
            account.run(out, name, scope=name == "em")


if __name__ == "__main__" and "controls" in sys.argv:
    controls()


def pit():
    c = db.connect()
    c.execute("set threads=5;set memory_limit='5GB'")
    for k in [
        "share_float",
        "stk_holdertrade",
        "stk_high_shock",
        "stk_alert",
        "ths_hot",
        "dc_hot",
        "anns_d",
        "block_trade",
        "daily",
    ]:
        c.read_parquet("E:/tigerboard_data/clean/" + k + ".parquet").create_view(k)
    for k, path in [
        ("risk", d / "v14_risk_chips.parquet"),
        ("cal", b / "cal.parquet"),
        ("panel", d / "multi_v9/panel.parquet"),
    ]:
        c.read_parquet(str(path)).create_view(k)
    c.execute(
        """create temp table z as select *,strptime(prev,'%Y%m%d') p from risk join cal using(dt)"""
    )
    t = c.execute(
        """with f as (select ts_code,dt,sum(float_ratio) filter(ann_date<=prev) as announced,sum(float_ratio) as eventual,min(ann_date) filter(ann_date>prev) future_notice from z join share_float using(ts_code) where float_date>prev and float_date<=strftime(p+interval 14 day,'%Y%m%d') group by 1,2),
 r as (select ts_code,dt,max(ann_date) filter(ann_date<=prev and ann_date>=strftime(p-interval 20 day,'%Y%m%d')) notice,min(ann_date) filter(ann_date>prev and close_date between strftime(p-interval 20 day,'%Y%m%d') and prev) later from z join stk_holdertrade using(ts_code) where in_de='DE' group by 1,2),
 s as (select ts_code,dt,max(trade_date) shock from z join stk_high_shock using(ts_code) where trade_date between strftime(p-interval 10 day,'%Y%m%d') and prev group by 1,2),
 a as (select ts_code,dt,max(start_date) alert from z join stk_alert using(ts_code) where prev between start_date and end_date group by 1,2),
 g as (select ts_code,dt,min(price/close-1) disc from z join block_trade using(ts_code) join daily using(ts_code,trade_date) where trade_date between strftime(p-interval 10 day,'%Y%m%d') and prev group by 1,2)
 select * from z left join f using(ts_code,dt) left join r using(ts_code,dt) left join s using(ts_code,dt) left join a using(ts_code,dt) left join g using(ts_code,dt)"""
    ).df()
    t.to_parquet(o / "audit.parquet", index=False)
    for col, val in [
        ("unlock_14d_ratio", t.announced.fillna(0).ge(2)),
        ("recent_reduce", t.notice.notna()),
        ("recent_high_shock", t.shock.notna()),
        ("in_alert", t.alert.notna()),
        ("block_min_disc", t.disc.lt(-0.05)),
    ]:
        flag = (
            t[col].ge(2)
            if col.startswith("unlock")
            else t[col].lt(-0.05) if col == "block_min_disc" else t[col].eq(1)
        )
        print(col, flag.sum(), val.sum(), (flag & ~val).sum(), (~flag & val).sum())
    print(
        "suspicious",
        len(
            t[
                t.unlock_14d_ratio.ge(2)
                & t.announced.fillna(0).lt(2)
                & t.future_notice.notna()
            ]
        ),
        len(t[t.recent_reduce.eq(1) & t.notice.isna() & t.later.notna()]),
    )
    for k, col, time, day, agg in [
        ("ths_hot", "thot", "rank_time", "trade_date", "-min(rank)"),
        ("dc_hot", "dhot", "rank_time", "trade_date", "-min(rank)"),
        (
            "anns_d",
            "warning",
            "rec_time",
            "ann_date",
            """max(regexp_matches(title,'立案调查|退市风险|违规担保|减持计划|业绩预亏')::int)""",
        ),
    ]:
        op = "<=" if k == "anns_d" else "="
        print(
            k,
            c.execute(
                f"""with p as (select ts_code,{day} prev,{agg} chk from {k} where replace(left({time},10),'-',''){op}{day} group by 1,2)
  select count(*),count({col}),count(*) filter({col} is distinct from chk),count(*) filter(prev>=dt) from panel left join p using(ts_code,prev)"""
            ).fetchone(),
        )
    print("ann")
    q = pd.read_parquet(d / "integrated/observe.parquet")
    for col in q.filter(regex="_date$"):
        print(col, q[col].count(), (q[col].fillna("") > q.prev).sum())


if __name__ == "__main__" and "pit" in sys.argv:
    pit()


def read(f):
    return pd.read_csv(f, dtype={"entry": str, "day": str, "dt": str})


def ledger(p):
    t = read(p)
    buys = t[t.side == "buy"].copy()
    if "source" in buys:
        buys["leg"] = np.where(
            buys.source == "base", 1, np.where(buys["first"] == 36, 2, 3)
        )
    sold = t[(t.side == "sell") & (t.qty > 0)].copy()
    sold["stamp"] = sold.day + "@" + sold["first"].astype(int).astype(str)
    sold = sold.groupby(["entry", "code"]).agg(
        exit=("stamp", ",".join), sold=("qty", "sum"), profit=("pnl", "sum")
    )
    buys = buys.set_index(["entry", "code"]).join(sold, validate="1:1")
    assert (buys[buys.qty > 0].qty == buys[buys.qty > 0].sold).all()
    return buys


def rank(x, field, col="place"):
    x = x.sort_values(["dt", field, "ts_code"], ascending=[True, False, True]).copy()
    x[col] = x.groupby("dt").cumcount() + 1
    return x


def leg1(x):
    x = x.copy()
    ok = (
        (x.p_prior > 0)
        & (x.p_seal > x.ref_seal)
        & (x.p_break < x.ref_break)
        & (x.p_premium > 0)
    )
    x["place"] = rank(x[ok], "p_prior").place
    x["prior_position"] = rank(x, "p_prior").place
    return x.set_index(KEY)


def morning(folder):
    raw = pd.read_parquet(
        folder / "morning.parquet", filters=[("dt", ">=", "20250701")]
    )
    pool = rules.from_snapshot(raw)
    ok = (
        pool.heat.ge(0.8)
        & pool.gain.between(-0.03, 0.04)
        & pool.trend
        & pool.bounce.ge(0.01)
        & pool.change5.lt(0.08)
        & pool.relative.gt(0)
    )
    pool["place"] = rank(pool[ok], "leader").place
    return raw.set_index(KEY), pool.set_index(KEY)


def late(x):
    ok = (
        x.gain.between(0.02, 0.04)
        & x.abnormal.ge(1.5)
        & x.retreat.ge(-0.01)
        & x.edge.ge(0)
        & x.slope.ge(0.003)
        & x.distance.lt(0.02)
    )
    if "score" not in x:
        x["score"] = x.p_fill * (x.p_profit - 0.02 * x.p_loss)
    x["place"] = rank(x[ok], "score").place
    return x.set_index(KEY)


def find(tab, k):
    return tab.loc[k].to_dict() if k in tab.index else {}


def explain(leg, v, w, orig, raw):
    if leg == 1:
        if not v:
            return "初筛", "首板样本缺席"
        fail = [
            s
            for s, test in [
                ("先验≤0", v["p_prior"] <= 0),
                ("封板未过均值", v["p_seal"] <= v["ref_seal"]),
                ("炸板未低于均值", v["p_break"] >= v["ref_break"]),
                ("隔夜溢价≤0", v["p_premium"] <= 0),
            ]
            if test
        ]
        if fail:
            return "评分", "、".join(fail)
        if v["place"] > 5:
            return "排名", f"先验第{int(v['place'])}"
        if v["gain"] < 0.07 - 1e-10:
            return "初筛", "前五后涨幅不足7%"
    elif leg == 2:
        if not raw:
            return "初筛", "早盘快照缺席"
        if not v:
            reasons = [
                s
                for s, test in [
                    ("昨日封板", raw["sealed"]),
                    ("金额不足", raw["cash5"] < 5e6),
                    ("价格≤MA20", raw["px"] <= raw["ma20"]),
                    ("MA10≤MA20", raw["ma10"] <= raw["ma20"]),
                    ("十日动量≤0", raw["change10"] <= 0),
                ]
                if test
            ]
            return "初筛", "、".join(reasons) or "行业缺失或不足8只"
        reasons = [
            s
            for s, test in [
                ("行业热度<80%", v["heat"] < 0.8),
                ("涨幅带外", not -0.03 <= v["gain"] <= 0.04),
                ("均线趋势", not v["trend"]),
                ("反弹不足", v["bounce"] < 0.01),
                ("五日涨幅过高", v["change5"] >= 0.08),
                ("行业相对强度≤0", v["relative"] <= 0),
            ]
            if test
        ]
        if reasons:
            return "初筛", "、".join(reasons)
        if v["place"] > 1:
            return "排名", f"龙头第{int(v['place'])}"
    else:
        if not v and w:
            return "初筛", "未跑赢行业均值（换行业后入池）"
        if not v:
            return "初筛", "突破样本缺席"
        reasons = [
            s
            for s, test in [
                ("涨幅带外", not 0.02 <= v["gain"] <= 0.04),
                ("量比不足", v["abnormal"] < 1.5),
                ("回撤过大", v["retreat"] < -0.01),
                ("未过前高", v["edge"] < 0),
                ("斜率不足", v["slope"] < 0.003),
                ("距离过大", v["distance"] >= 0.02),
            ]
            if test
        ]
        if reasons:
            return "初筛", "、".join(reasons)
        if v["place"] > 1:
            return "排名", f"突破第{int(v['place'])}"
    return "入选", "通过"


def trace():
    old = ledger(d / "pulse/hold_normal_orders.csv")
    pd.testing.assert_frame_equal(old, ledger(o / "full/hold_normal_orders.csv"))
    old = old[old.qty > 0].sort_values("profit", ascending=False)
    assert len(old) == 129 and abs(old.profit.sum() - 51350.56) < 0.005
    cal = pd.read_parquet(b / "cal.parquet")
    h = pd.read_parquet(b / "history.parquet")
    flags = account.gates(h, pd.read_parquet(b / "index.parquet"), cal)
    prev = cal.set_index("dt").prev.to_dict()
    breadth = (
        pd.read_parquet(d / "integrated/market.parquet").set_index("dt").breadth_median
    )
    raw, m = morning(b)
    _, mi = morning(o / "industry")
    c = late(pd.read_parquet(b / "breakout/ten.parquet"))
    ci = late(pd.read_parquet(o / "industry/breakout/ten.parquet"))
    a0 = leg1(
        pd.read_parquet(o / "full/scored.parquet").rename(
            columns={"prior_score": "p_prior"}
        )
    )
    mm = pd.read_parquet(o / "full/morning.parquet")
    mm["final"] = 0.8 * mm.score + 0.2 * mm.confirmation
    for k in ["leader", "score", "final"]:
        mm[k + "_rank"] = rank(mm, k).place
    m0 = mm.set_index(KEY)
    cc = pd.read_parquet(o / "full/pred.parquet")
    c0 = late(cc[cc.decision == 60].copy())
    ex0 = (
        pd.read_parquet(o / "full/exit/exit.parquet")
        .set_index(["ts_code", "decision"])
        .score
    )
    rows = []
    for variant in ["qq", "em_scope"]:
        name = variant.split("_")[0]
        a = leg1(pd.read_parquet(b / name / "first.parquet"))
        ex = pd.read_parquet(b / name / "exit.parquet").set_index(KEY).p_exit
        risk = pd.read_parquet(b / name / "mood.parquet").set_index("dt").risk
        nav = read(b / variant / "normal_nav.csv").set_index("day")
        trades = ledger(b / variant / "normal_orders.csv")
        bought = trades[trades.qty > 0]
        actual = {
            dt: "；".join(f"{code} {r.profit:+.2f}" for (_, code), r in g.iterrows())
            for dt, g in bought.groupby(level="entry")
        }
        for pos, ((day, code), r) in enumerate(old.iterrows(), 1):
            key = (code, day)
            leg = int(r.leg)
            prior = prev[day]
            f = flags.loc[day].to_dict() if day in flags.index else {}
            v = find([None, a, m, c][leg], key)
            w = find([None, a, mi, ci][leg], key)
            orig = find([None, a0, m0, c0][leg], key)
            assert orig, (leg, key)
            snap = find(raw, key)
            z = find(trades, (day, code))
            gates = []
            if variant == "qq" or leg != 1:
                if not f:
                    gates.append("缺指数")
                else:
                    if variant == "qq" or leg == 2:
                        if not f["bull"]:
                            gates.append("非多头")
                        if not f["macd"]:
                            gates.append("MACD")
                    if leg == 3 and not f["momentum"]:
                        gates.append("动量")
                    if not f["wide"] >= 0.2:
                        gates.append("广度")
            pool, reason = explain(leg, v, w, orig, snap)
            status = z.get("status", "")
            overlap = z.get("qty", 0) > 0
            if overlap:
                if r.exit != z["exit"]:
                    group, why = (
                        "退出",
                        {
                            1: "sell_open否决分跨阈值",
                            2: "含买费成本跨止损线",
                            3: "分批卖出与余量递延",
                        }[leg],
                    )
                elif r.qty != z["qty"]:
                    group, why = "数量", "成交数量不同"
                else:
                    group, why = "同单", "同量同退出"
            elif status == "risk":
                group, why = "闸门", "情绪risk"
            elif status:
                held = str(nav.held.get(prior, "")).split(",")
                group = (
                    "仓位现金" if status in ["held_or_full", "cash_or_lot"] else "撮合"
                )
                why = {
                    "held_or_full": "已持有" if code in held else "槽位用尽",
                    "cash_or_lot": "现金或不足一手",
                }.get(status, status)
            elif gates:
                group, why = "闸门", "+".join(gates)
            elif pool != "入选":
                group, why = pool, reason
            elif leg == 3:
                group, why = "补位", "早盘优先"
            else:
                raise AssertionError((variant, key, leg))
            if reason == "未过前高" and abs(v["edge"]) < 1e-12:
                reason = "前高浮点边界"
                if group == "初筛":
                    why = reason
            row = dict(
                variant=variant,
                profit_rank=pos,
                entry=day,
                code=code,
                leg=leg,
                old_pnl=r.profit,
                free_pnl=z["profit"] if overlap else 0,
                category=group,
                reason=why,
                free_buys=actual.get(day, "无"),
                free_status=status,
                old_qty=r.qty,
                free_qty=z.get("qty"),
                old_weight=r.weight,
                free_weight=z.get("weight"),
                free_request=z.get("requested"),
                old_exit=r.exit,
                free_exit=z.get("exit"),
                free_leg=z.get("leg"),
                gate="+".join(gates),
                risk=risk.get(prior, True),
                free_wide=f.get("wide"),
                old_wide=breadth.get(day),
                ungated=reason,
                prior_cash=nav.cash.get(prior, 50000),
                prior_positions=nav.positions.get(prior, 0),
            )
            prior_orders = (
                trades.loc[day] if day in trades.index.levels[0] else trades.iloc[:0]
            )
            prev_orders = (
                prior_orders.iloc[: prior_orders.index.get_loc(code)]
                if status
                else prior_orders.iloc[:0]
            )
            row["before_orders"] = ";".join(
                str(c) + " " + str(u.status) for c, u in prev_orders.iterrows()
            )
            row["available_before"] = (
                row["prior_cash"] - prev_orders.amount.sum() - prev_orders.fee.sum()
            )
            row["old_requested"] = r.requested
            row["free_limit"] = z.get("limit")
            row["old_limit"] = r["limit"]
            row["old_amount"] = r.amount
            row["free_amount"] = z.get("amount")
            if overlap and r.exit != z["exit"]:
                divergence = min(set(r.exit.split(",")) ^ set(z["exit"].split(",")))[:8]
                row.update(
                    divergence=divergence,
                    old_sell_score=ex0.get((code, divergence)),
                    free_sell_score=ex.get((code, divergence)),
                )
            if leg == 2 and not v:
                row["free_sector"] = snap.get("sector")
            for label, rec in [
                ("old", orig),
                ("free", v),
                ("sw", w if leg != 1 else {}),
            ]:
                for (
                    col
                ) in "place prior_position p_seal ref_seal p_break ref_break p_prior p_premium sector heat relative change10 ma10 ma20 leader leader_rank score_rank final_rank learned confirmation score edge abnormal".split():
                    if col in rec:
                        row[label + "_" + col] = rec[col]
            rows.append(row)
        only = bought[~bought.index.isin(old.index)]
        only.to_csv(o / f"{variant}_only.csv")
    x = pd.DataFrame(rows)
    x.to_csv(o / "trace.csv", index=False)
    print(
        x.groupby(["variant", "category"])
        .agg(n=("entry", "size"), old=("old_pnl", "sum"), free=("free_pnl", "sum"))
        .round(2)
    )
    print(
        x.groupby(["leg", "ungated"])
        .size()
        .loc[lambda q: q.index.get_level_values(1).str.contains("缺席")]
    )


if __name__ == "__main__" and "trace" in sys.argv:
    trace()


def auction():
    x = pd.read_parquet(d / "integrated/observe.parquet")
    files = [
        str(Path("E:/tigerboard_data/auction_research") / (day + ".parquet"))
        for day in sorted(x.dt.unique())
    ]
    with connect() as c:
        c.register("x", x)
        c.read_parquet(files).create_view("ticks")
        y = c.execute(
            """with z as (select ts_code,date::varchar dt,time tm,bid_vol1 v,volume,price from ticks)
  select ts_code,dt,count(*) n,max(tm) last_tick,count(*) filter(tm<=92500000) through25,
  count(*) filter(tm<=92500000 and v>0) nonzero,arg_max(v,tm) filter(tm<=92500000) book25,
  arg_max(v,tm) book,arg_max(volume,tm) volume from z semi join x using(ts_code,dt) group by 1,2"""
        ).df()
    y = x[KEY + ["auc_ticks", "auc_log_vol925"]].merge(
        y, on=KEY, how="left", validate="1:1"
    )
    y["implied"] = np.expm1(y.auc_log_vol925).round()
    for k in ["n", "through25", "nonzero"]:
        print(k, y[k].eq(y.auc_ticks).sum())
    for k in ["book25", "book", "volume"]:
        print(k, y[k].eq(y.implied).sum())
    print("last", y.last_tick.max(), len(y))
    y.to_csv(o / "l2.csv", index=False)


def sample():
    r = pd.read_parquet(d / "timing_v1/research_936.parquet").rename(
        columns={"buy_day": "dt"}
    )
    s = pd.read_parquet(d / "account_v1/signals.parquet").rename(
        columns={"buy_day": "dt"}
    )
    print("signals", s.dt.min(), s.dt.max(), len(s), s.dt.lt("20250701").sum())
    print(
        "known<=buy",
        r.known.fillna("99999999").le(r.dt).sum(),
        "after",
        r.known.fillna("").gt(r.dt).sum(),
    )
    print("signal coverage", len(r.merge(s, on=KEY)))
    for name in ["qq", "em"]:
        a, x = fit.attach(
            pd.read_parquet(b / "boards.parquet"),
            fit.pool_rows() if name == "em" else None,
        )
        fit.labels(a, x, b)
        y = a.merge(
            r,
            on=KEY,
            how="outer",
            indicator=True,
            suffixes=["", "_old"],
            validate="1:1",
        )
        first = y.dt.lt("20250701")
        y["eligible"] = (
            first & y.known.fillna("99999999").lt("20250701") & y.prior.notna()
        )
        y["old"] = (
            first & y.known_old.fillna("99999999").lt("20250701") & y.label.notna()
        )
        y["signal"] = pd.MultiIndex.from_frame(y[KEY]).isin(
            pd.MultiIndex.from_frame(s[KEY])
        )
        print(
            name, y[y.eligible].groupby([y.dt.lt("20250206"), "signal", "old"]).size()
        )
        print(y[first].groupby("_merge", observed=True).size())
        joint = y[y.old & y.eligible]
        print(
            "matched",
            len(joint),
            "labels",
            np.isclose(joint.prior, joint.label, atol=1e-8).sum(),
            "known",
            joint.known.eq(joint.known_old).sum(),
        )
        for col in ["gain", "amplitude", "strength", "recent_value", "from_open"]:
            print(
                col,
                np.isclose(
                    joint[col], joint[col + "_old"], rtol=1e-8, atol=1e-10
                ).sum(),
            )
        y[first & y.eligible.ne(y.old)][
            KEY + ["eligible", "old", "signal", "known", "known_old"]
        ].to_csv(o / f"{name}_sample.csv", index=False)


if __name__ == "__main__" and "sample" in sys.argv:
    auction()
    sample()


def recompute():
    from dh.research import integrated as ig, multisource as v9
    from dh.data.duck import connect as rawdb

    m = pd.read_parquet(d / "integrated/observe.parquet")
    p = pd.read_parquet(d / "multi_v9/panel.parquet")
    with rawdb(4) as c:
        z = ig.disclosures(c, m)
        panel = v9.panel(c, p[["ts_code", "dt", "prev"]])
    for cur, ref in [(z, m), (panel, p)]:
        for k in cur.columns:
            if k in KEY:
                continue
            if pd.api.types.is_numeric_dtype(cur[k]):
                bad = ~np.isclose(
                    cur[k].astype(float),
                    ref[k].astype(float),
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                )
            else:
                bad = cur[k].fillna("").ne(ref[k].fillna(""))
            print(k, bad.sum(), len(cur))
    t = pd.read_parquet(o / "audit.parquet")
    y = db.sql(
        """select ts_code,dt,sum(float_ratio) as tot from t join 'E:/tigerboard_data/clean/share_float.parquet' using(ts_code)
 where ann_date<=prev and float_date>prev and float_date<=strftime(strptime(dt,'%Y%m%d')+interval 14 day,'%Y%m%d') group by 1,2"""
    ).df()
    t = t.merge(y, on=KEY, how="left")
    print(
        "unlock",
        ((t.tot.fillna(0) >= 2) != t.unlock_14d_ratio.ge(2)).sum(),
        (abs(t.tot.fillna(0) - t.unlock_14d_ratio) > 1e-6).sum(),
    )
    print("invalid", t.dt.le(t.prev).sum())
    print(
        "day14",
        t.loc[(t.tot >= 2) & t.announced.isna(), KEY].merge(m[KEY], on=KEY).shape,
    )
    a = pd.read_parquet(b / "morning.parquet", filters=[("dt", ">=", "20250701")])
    z = a[a.ts_code.isin(["002444.SZ", "601021.SH", "000552.SZ"])]
    for code, day in [
        ("601021.SH", "20251229"),
        ("000552.SZ", "20251023"),
        ("002444.SZ", "20251029"),
    ]:
        tab = pd.read_csv(o / "trace.csv")
        if code == "002444.SZ":
            day = str(tab[(tab.code == code) & (tab.leg == 2)].entry.iloc[0])
        sec = z[(z.dt == day) & (z.ts_code == code)].sector.item()
        print(code, day, sec, len(a[(a.dt == day) & (a.sector == sec)]))
    with connect() as c:
        features.state(c, b)
        features.force(c)
        q = features.break_sql(60).split("select *,g gain,g-industry")[0]
        print(
            c.execute(
                q
                + """select ts_code,dt,g,industry,edge from r where (dt='20251229' and ts_code='601021.SH') or (dt='20251023' and ts_code='000552.SZ')"""
            ).fetchall()
        )


if __name__ == "__main__" and "verify" in sys.argv:
    recompute()


def factorial():
    for variant in ["industry", "feb", "both"]:
        path = o / variant
        if variant == "both":
            path.mkdir(exist_ok=True)
            (path / "breakout").mkdir(exist_ok=True)
            for file in [
                "history",
                "morning",
                "breakout/ten",
                "index",
                "bars",
                "execution66",
                "cal",
            ]:
                shutil.copyfile(
                    o / "industry" / f"{file}.parquet", path / f"{file}.parquet"
                )
            for name in ["em", "qq"]:
                (path / name).mkdir(exist_ok=True)
                for k in ["first", "exit", "mood"]:
                    shutil.copyfile(
                        o / "feb" / name / f"{k}.parquet", path / name / f"{k}.parquet"
                    )
                account.run(path, name, scope=name == "em")
        account.run(path, "qq", scope=True)


if __name__ == "__main__" and "factorial" in sys.argv:
    factorial()


def reconstruction():
    from dh.sim.account import outcome, Bar

    with connect() as c:
        for k, p in [
            ("s", d / "account_v1/signals.parquet"),
            ("r", d / "timing_v1/research_936.parquet"),
            ("w", d / "timing_v1/windows.parquet"),
            ("bars", b / "bars.parquet"),
            ("h", b / "history.parquet"),
            ("adj", Path("E:/tigerboard_data/clean/adj_factor.parquet")),
        ]:
            c.read_parquet(str(p)).create_view(k)
        q = c.execute(
            """with elig as (select s.ts_code,buy_day from s join w on s.ts_code=w.ts_code and s.buy_day=w.day and win=931 where n=5 and vwap between lo-0.005 and hi+0.005)
 select count(*) filter(elig.ts_code is null),count(*) filter(r.ts_code is null),count(*) from elig full join r using(ts_code,buy_day)"""
        ).fetchone()
        print("keys", q)
        assert q == (0, 0, 21104)
        c.execute(
            """create temp table u as select ts_code,dt,case when minute_no<=35 then 931 else 936 end win,sum(amount)/sum(vol) vwap,min(low) lo,max(high) hi,count(*) n from bars where dt>='20250206' and minute_no between 31 and 40 group by 1,2,3"""
        )
        a = c.execute(
            """select u.ts_code,u.dt,u.win,h.close,adj_factor,h.up_limit,h.down_limit,u.vwap,u.lo,u.hi,u.n from u join h using(ts_code,dt) join adj on adj.ts_code=u.ts_code and adj.trade_date=u.dt semi join (select distinct ts_code,buy_day from s) v on v.ts_code=u.ts_code and u.dt between v.buy_day and strftime(strptime(v.buy_day,'%Y%m%d')+interval 35 day,'%Y%m%d')"""
        ).fetchall()
        r = c.execute("select ts_code,buy_day,label,known from r").df()
        print(
            "trade dates",
            c.execute(
                "select count(*) from r join (select dt,prev from read_parquet(?)) t on r.buy_day=t.dt where t.prev<>r.trade_date",
                [str(b / "cal.parquet")],
            ).fetchall(),
        )
    days = pd.read_parquet(b / "cal.parquet").dt.tolist()
    windows = {
        k: {(code, dt): Bar(*vals) for code, dt, win, *vals in a if win == k}
        for k in [931, 936]
    }
    r["new"], r["maturity"] = zip(
        *(
            outcome(
                x.ts_code,
                days.index(x.buy_day) - 1,
                days,
                windows[936],
                exit_market=windows[931],
                max_days=15,
            )
            for x in r.itertuples()
        )
    )
    r["error"] = ~np.isclose(r.new, r.label, equal_nan=True, atol=1e-9, rtol=1e-9)
    r["time_error"] = r.known.fillna("").ne(r.maturity.fillna(""))
    print("error", r.error.sum(), r.time_error.sum(), r.new.count(), r.label.count())
    r[r.error | r.time_error].to_csv(o / "label_mismatch.csv", index=False)


if __name__ == "__main__" and "labels" in sys.argv:
    reconstruction()


def slots():
    # Sensitivity in a fresh, untracked copy. Run from a separate interpreter.
    from dh.sim import minute_fills

    assert (o / "slot_src").resolve() in Path(minute_fills.__file__).resolve().parents
    target = o / "slots"
    target.mkdir(exist_ok=True)
    for f in [
        "cal",
        "history",
        "bars",
        "execution66",
        "index",
        "morning",
        "breakout/ten",
    ] + [f"{q}/{n}" for q in ["em", "qq"] for n in ["first", "exit", "mood"]]:
        p = target / (f + ".parquet")
        p.parent.mkdir(exist_ok=True)
        shutil.copyfile(b / (f + ".parquet"), p)
    for name in ["qq", "em"]:
        account.run(target, name, scope=name == "em")


if __name__ == "__main__" and "slots" in sys.argv:
    slots()


def export():
    import itertools

    docs = Path("docs")

    def save(x, k):
        x.to_csv(
            docs / f"hold-129-{k}.csv",
            encoding="utf-8-sig",
            index=False,
            lineterminator="\n",
        )

    x = read(o / "trace.csv")
    assert len(x) == 258 and not x.duplicated(["variant", "entry", "code"]).any()
    x["change"] = x.free_pnl - x.old_pnl
    save(x, "trades")
    save(x[x.profit_rank <= 20], "top20")
    flow = []
    extras = []
    tables = []
    for name in ["qq", "em_scope"]:
        t = x[x.variant == name]
        other = read(o / f"{name}_only.csv").assign(variant=name)
        extras.append(other)
        total = t.old_pnl.sum()
        free = pd.read_csv(b / name / "summary.csv").iloc[0]
        assert len(t) == 129 and t.free_qty.gt(0).sum() + len(other) == free.trades
        for group in [
            "闸门",
            "初筛",
            "评分",
            "排名",
            "仓位现金",
            "数量",
            "退出",
            "同单",
            "免费独有",
        ]:
            sub = t[t.category == group]
            n, old, new = len(sub), sub.old_pnl.sum(), sub.free_pnl.sum()
            if group == "免费独有":
                n, new = len(other), other.profit.sum()
            total += new - old
            flow.append(
                dict(
                    variant=name,
                    category=group,
                    count=n,
                    old=old,
                    free=new,
                    change=new - old,
                    running=total,
                )
            )
        assert abs(total - free.ret * 50000) < 1e-7
        tables.extend(
            [
                "",
                "### " + name,
                "",
                "类别|笔数|原净利|免费净利|变动|累计净利",
                "---|---:|---:|---:|---:|---:",
                "原账本|129|51350.56|—|—|51350.56",
            ]
        )
        for z in flow[-9:]:
            tables.append(
                "{category}|{count}|{old:.2f}|{free:.2f}|{change:+.2f}|{running:.2f}".format(
                    **z
                )
            )
    save(pd.DataFrame(flow), "waterfall")
    save(pd.concat(extras), "free-only")
    tables.extend(
        [
            "",
            "## 原版前 20 笔盈利交易",
            "",
            "两版逐笔对照。同行其他买单展示其最终净损益，包含同股。多笔原交易同日时不能重复计入这些金额。排序按原交易净利润。",
            "",
            "日期|代码|腿|原净利|qq 首个差异或命中|qq 当日实买与盈亏|em_scope 差异或命中|em_scope 当日实买与盈亏",
            "---|---|---:|---:|---|---|---|---",
        ]
    )
    for l, r in zip(
        x[x.variant == "qq"].head(20).itertuples(),
        x[x.variant == "em_scope"].head(20).itertuples(),
    ):
        assert l.code == r.code and l.entry == r.entry
        tables.append(
            f"{l.entry}|{l.code}|{l.leg}|{l.old_pnl:+.2f}|{l.reason}|{l.free_buys}|{r.reason}|{r.free_buys}"
        )
    (o / "tables.md").write_text("\n".join(tables), encoding="utf8")
    controls = []
    for mode in ["frozen", "feb", "match", "industry", "both", "slots"]:
        p = b if mode == "frozen" else o / mode
        for name in ["qq", "qq_scope", "em_scope"]:
            f = p / name / "summary.csv"
            if f.exists():
                z = pd.read_csv(f)
                controls.append(
                    z[z.case.isin(["normal", "stress", "omit5", "restart2026"])].assign(
                        mode=mode
                    )
                )
    save(pd.concat(controls), "controls")
    a = {}
    controls = []
    for k in [0, 1]:
        t = pd.read_csv(
            o / "cached" / ("ref" if k else "no_chips_auction") / "summary.csv"
        )
        t = t[t.condition.isin(["normal", "stress"]) & t.strategy.ne("baseline")].copy()
        assert not t.stale.sum() and not t.open_end.sum()
        controls.append(t.assign(first_enabled=k))
        for (i, j), f in zip(
            [(0, 0), (0, 1), (1, 0), (1, 1)],
            ["leader_plain_late", "leader", "no_theme_flow", "hold"],
        ):
            a[k, i, j] = (
                t[(t.strategy == f) & (t.condition == "normal")].ret.item() * 50000
            )
    save(pd.concat(controls), "cached-controls")
    v = np.zeros(3)
    for p in itertools.permutations(range(3)):
        s = [0] * 3
        for k in p:
            start = a[tuple(s)]
            s[k] = 1
            v[k] += (a[tuple(s)] - start) / 6
    assert (
        abs(a[1, 1, 1] - 51350.56) < 0.005
        and abs(v.sum() + a[0, 0, 0] - a[1, 1, 1]) < 1e-7
    )
    print(v)
    z = pd.read_parquet(o / "audit.parquet")
    save(
        z.loc[
            z.unlock_14d_ratio.ge(2) & z.announced.fillna(0).lt(2),
            ["ts_code", "dt", "prev", "unlock_14d_ratio", "announced"],
        ],
        "unlock-boundary",
    )


if __name__ == "__main__" and "export" in sys.argv:
    export()


def source_first():
    with connect() as c:
        c.read_parquet(str(d / "timing_v1/research_936.parquet")).create_view("r")
        x = c.execute(
            """with px as (select ts_code,trade_date,lag(amount) over(partition by ts_code order by trade_date) old_cash from 'E:/tigerboard_data/clean/daily.parquet' where trade_date>='20240101')
  select r.ts_code,r.trade_date,r.buy_day,r.winner_rate,r.chip_conc,r.auc_ratio,
  z.winner_rate as winner,(z.cost_85pct-z.cost_15pct)/nullif(z.cost_50pct,0) conc,a.amount/nullif(px.old_cash*1000,0) auction
  from r left join px using(ts_code,trade_date) left join 'E:/tigerboard_data/clean/cyq_perf.parquet' z using(ts_code,trade_date)
  left join 'E:/tigerboard_data/clean/stk_auction_o.parquet' a using(ts_code,trade_date)"""
        ).df()
        assert len(x) == 21104
        for k, t in [
            ("winner_rate", "winner"),
            ("chip_conc", "conc"),
            ("auc_ratio", "auction"),
        ]:
            print(
                k,
                np.isclose(x[k], x[t], rtol=1e-10, atol=1e-12, equal_nan=True).sum(),
                x[k].notna().sum(),
            )


if __name__ == "__main__" and "first" in sys.argv:
    source_first()
