"""Read-only PC reports and atomic research builds, separate from the v1 default portfolio."""

import json
import tempfile
import time
from pathlib import Path
import pandas as pd
import numpy as np
from . import auction, signals, backtest, forward
from .auction import ROOT
from dh.live.monitor import date_key

MODES = (
    "pulse_build",
    "pulse_report",
    "pulse_day",
    "pulse_replay",
    "pulse_prepare",
    "pulse_capture",
    "pulse_forward",
    "pulse_cases",
    "pulse_marks",
)


def records(frame):
    return json.loads(frame.to_json(orient="records", force_ascii=False))


def current():
    path = ROOT / "current"
    if not path.exists():
        raise ValueError("Run pulse_build first")
    key = path.read_text().strip()
    if not key.isdigit():
        raise ValueError("Invalid publication")
    return ROOT / key


def publish():
    auction.build()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp)
        (dest / "audit.csv").write_bytes((ROOT / "audit.csv").read_bytes())
        signals.build(dest)
        backtest.compare(dest)
        summary = pd.read_csv(dest / "summary.csv")
        if not np.isfinite(summary[["ret", "dd", "exposure"]]).all().all():
            raise ValueError("Non-finite research results")
        key = str(time.time_ns())
        # Publish only after all artifacts have been checked.
        final = ROOT / key
        final.mkdir()
        for p in dest.iterdir():
            p.replace(final / p.name)
        marker = dest / "current"
        marker.write_text(key)
        marker.replace(ROOT / "current")
    return report(final)


def report(dest):
    audit = pd.read_csv(
        dest / "audit.csv" if (dest / "audit.csv").exists() else ROOT / "audit.csv",
        dtype={"dt": str},
    )
    funnel = []
    for tag in ("35", "40", "no_l2"):
        rows = pd.read_parquet(dest / f"rank{tag}.parquet")
        positive = rows.board.eq(1) & rows.next_board.eq(2) & rows.third_board.eq(3)
        top = rows.loc[rows["rank"].eq(1) & rows.maturity.notna()]
        funnel.append(
            dict(
                scan=tag,
                count=len(rows),
                recall=int(positive.sum()),
                top3=int((positive & rows["rank"].le(3)).sum()),
                seal_rate=top.seal.mean(),
                promotion_rate=top.promote.mean(),
                predicted=top.est_seal.mean(),
                brier=float(((top.seal - top.est_seal) ** 2).mean()),
            )
        )
    return dict(
        build=dest.name,
        mode="research",
        results=records(pd.read_csv(dest / "summary.csv")),
        missing=records(audit[audit.stocks.eq(0)]),
        auction=records(audit.groupby("exchange").sum(numeric_only=True).reset_index()),
        funnel=funnel,
    )


LABELS = {
    "ice": "冰点反转",
    "crowd": "逆势抱团",
    "relay": "主线接力候选",
    "returning": "龙回头",
}


def explain(row):
    facts = [LABELS[t] for t in row.tracks.split(",")]
    facts.extend(
        [
            f"相对主板中位数 {row.relative:+.2%}",
            f"前20日涨停 {int(row.boards)} 次",
            f"早盘成交额为近20日日均的 {row.activity:.1%}",
        ]
    )
    risks = []
    if row.quality:
        facts.append(f"09:24 前末次匹配价至开盘 {row.rush:+.2%}")
        if row.imbalance < 0:
            risks.append("尾段未匹配量偏卖方")
    else:
        risks.append("缺少可靠的竞价路径")
    if row.est_net <= 0:
        risks.append("三日收益代理预测非正")
    if row.gain > 0.05:
        risks.append("已上涨超过5%，注意追高风险")
    if getattr(row, "warnings", ""):
        risks.append(row.warnings)
    if not getattr(row, "quote_ok", True):
        risks.append("卖一无效或临近涨停")
    if pd.notna(row.peer):
        facts.append(
            f"昨日题材 {row.theme}，同组其他股票平均 {row.peer:+.2%}，领先 {row.peer_edge:+.2%}"
        )
    if row.est_broken > row.est_seal:
        risks.append("冲板未封的估计概率高于封板")
    if row.est_fill_lot < 0.6:
        risks.append("按分钟模型一手成交机会偏低")
    return dict(
        evidence=facts,
        risks=risks,
        lesson="复盘时先检查实际成交机会，再区分封板、晋级和最终盈亏。",
    )


def view(x, mood):
    if x.empty:
        return dict(state=records(mood), rows=[], mode="watch_only")
    x = x.sort_values("rank")
    out = records(
        x[
            signals.KEY
            + signals.TRACKS
            + [
                "tracks",
                "minute",
                "px",
                "quality",
                "gain",
                "rush",
                "score",
                "rank",
                "trained_through",
                "peer",
                "peer_edge",
                "theme",
            ]
            + ["est_" + t for t in signals.TARGETS]
            + [k for k in ("name", "qty", "quote_time", "quote_ok") if k in x]
        ]
    )
    styles = {
        "execution": signals.shortlist(x, style="execution"),
        "balanced": signals.shortlist(x),
        "impulse": signals.impulse(x).head(1),
        "recovery": signals.recovery(x),
    }
    styles.update({track: signals.shortlist(x, track) for track in signals.TRACKS})
    styles["deep"] = signals.recovery(x, -2.5)
    styles = {k: set(v.ts_code) for k, v in styles.items()}
    for record, r in zip(out, x.itertuples()):
        record.update(explain(r))
        if "auction_source" in mood and mood.auction_source.iloc[0] == "retail_proxy":
            record["risks"].append("零售报价代理，未完成逐日L2一致性验证")
        record["selected"] = [k for k, v in styles.items() if r.ts_code in v]
        record["balanced_reason"] = (
            "净收益代理未过零"
            if r.est_net <= 0
            else (
                "综合候选优先级第一"
                if "balanced" in record["selected"]
                else "通过收益门槛，但其他候选优先级更高"
            )
        )
        if r.ice:
            record["lesson"] = (
                "先比较昨日跌幅与今日开盘，再看昨日涨停股整体能否修复。单只高开不能证明冰点结束。"
            )
        elif r.returning:
            record["lesson"] = (
                "检查前期涨停后是否重新走强，再对比同题材其他股票。低位反弹也可能只是短期修复。"
            )
        elif r.crowd:
            record["lesson"] = (
                "相对强度可能来自市场普跌。复盘时把个股绝对涨幅、流动性与相对涨幅分开看。"
            )
        elif r.relay:
            record["lesson"] = (
                "分别复核冲板、封板和次日晋级。即使最终封板，也可能无法在限价内成交。"
            )
        if "quote_ok" in record and not record["quote_ok"]:
            record["selected"] = []
    return dict(mode="watch_only", rows=out, state=records(mood))


def dispatch(cmd, dt, strategy, condition):
    if dt is not None:
        date_key(dt)
    if cmd == "pulse_build":
        return publish()
    dest = current()
    if cmd == "pulse_report":
        return report(dest)
    if cmd == "pulse_replay":
        if strategy == "filtered":
            strategy = "baseline"
        meta = pd.read_csv(dest / "summary.csv")
        hit = meta[(meta.strategy == strategy) & (meta.condition == condition)]
        if len(hit) != 1 or condition not in ("normal", "stress"):
            raise ValueError("Unknown account or scenario")
        prefix = f"{strategy}_{condition}"

        def table(suffix):
            df = pd.read_csv(
                dest / f"{prefix}_{suffix}.csv", dtype={"day": str, "entry": str}
            )
            if dt and dt not in set(
                pd.read_csv(dest / f"{prefix}_nav.csv", dtype=str).day
            ):
                raise ValueError("No account session")
            return records(df if not dt else df[df.day.eq(dt)])

        orders = table("orders")
        path = dest / "hold_trace.json"
        if prefix == "hold_normal" and path.exists():
            evidence = {(r["day"],r["code"]):r for r in json.loads(path.read_text("utf8"))}
            for o in orders:
                item = evidence.get((o["entry"],o["code"]))
                if item:
                    o["reason"] = " · ".join(item[k] for k in ("time","title","why"))
        return dict(summary=records(hit)[0], orders=orders, nav=table("nav"))
    if cmd == "pulse_capture":
        if dt:
            raise ValueError("Use current clock")
        return view(*forward.capture(dest))
    date_key(dt)
    if cmd == "pulse_prepare":
        x = forward.prepare(dt)
        return dict(dt=dt, prev=x.prev.iloc[0], count=len(x))
    if cmd == "pulse_marks":
        from dh.live.forward import mark_paths

        return {
            minute: mark_paths(
                dt, sorted((ROOT / "forward" / dt).glob(minute + "*_watch.parquet"))
            )
            for minute in ("0935", "0940")
        }
    if cmd == "pulse_forward":
        return [
            dict(
                stamp=p.name.split("_")[0],
                **view(
                    pd.read_parquet(p),
                    pd.read_parquet(p.with_name(p.name.replace("_watch", "_mood"))),
                ),
            )
            for p in sorted((ROOT / "forward" / dt).glob("*_watch.parquet"))
        ]
    if cmd == "pulse_cases":
        # Return both winning and losing prior examples. Never include immature labels.
        x = pd.read_parquet(dest / "rank35.parquet")
        if strategy not in signals.TRACKS:
            raise ValueError("Choose a track")
        prior = (
            x[x[strategy] & x.maturity.lt(dt) & x.net.notna()]
            .sort_values(["dt", "score"], ascending=[False, False])
            .drop_duplicates("dt")
            .head(60)
        )
        return records(
            prior[
                [
                    "dt",
                    "ts_code",
                    "tracks",
                    "gain",
                    "rush",
                    "est_net",
                    "net",
                    "board",
                    "next_board",
                    "maturity",
                ]
            ]
        )
    if cmd != "pulse_day":
        raise ValueError("Unknown pulse command")
    result = {}
    for minute in (35, 40):
        mood = pd.read_parquet(
            dest / f"mood{minute}.parquet", filters=[("dt", "=", dt)]
        )
        if mood.empty or dt < "20250701":
            raise ValueError("Outside walk-forward period")
        rows = pd.read_parquet(
            dest / f"rank{minute}.parquet", filters=[("dt", "=", dt)]
        )
        result[f"09{minute}"] = view(rows, mood)
    return result
