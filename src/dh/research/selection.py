"""Walk-forward stock selection on the same first-board pool and execution rules."""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from dh.research.fill_cache import PREV, OUT as OLD, extract
from dh.research.four_models import ENTRY
from dh.research.execution_study import market_data
from dh.research.sell_open import sentiment, calendar
from dh.sim.minute_fills import Policy, replay, valid

OUT = OLD.parent / "selection_v3"
START = "20250701"
FEATURES = ENTRY + [
    "temp",
    "temp_chg",
    "prem_close",
    "ld",
    "lu",
    "jj_rate_main",
    "market_breadth",
]


def prepare():
    OUT.mkdir(exist_ok=True)
    days = calendar()
    reg = sentiment(days)
    x = pd.read_parquet(PREV / "entry_eval.parquet")
    sig = x[["ts_code", "dt"]].rename(columns={"ts_code": "code", "dt": "day"})
    raw = OUT / "minutes.parquet"
    extract(sig, raw)
    picks = sig.groupby("day").code.apply(list).to_dict()
    market, paths, _ = market_data(days, picks, raw)
    exits = pd.read_parquet(OLD / "exit.parquet").dropna(subset=["score"])
    preds = {(r.ts_code, r.decision): r.score for r in exits.itertuples()}
    risk = dict(zip(reg.decision, reg.risk))
    return days, market, paths, preds, risk, x, reg


def labels(days, market, paths, x, reg):
    # Fixed 10k budget, frozen sealed-close exit (no dependence on future fitted forecasts).
    idx = {d: i for i, d in enumerate(days)}
    records = []
    for r in x.itertuples():
        d, c = r.dt, r.ts_code
        i = idx[d]
        b = market.get((c, d))
        early = paths.get((c, d), {}).get(35)
        if not valid(b) or not early or not 0 < early.close < b.up - 0.005:
            continue
        if abs(early.close - r.early_px) > 0.005:
            raise ValueError("inconsistent morning price")
        following = market.get((c, r.next_day))
        promoted = (
            float(round(following.close * 100) == round(following.up * 100))
            if valid(following) and r.seal
            else np.nan
        )
        # Stop labeling at day 14. Unresolved positions stay unlabeled, never drop the candidate.
        _, t = replay(
            days[i : i + 15], market, paths, {d: [c]}, {}, {}, Policy(), "sealed", False
        )
        done = t[-1]["status"] == "sell"
        net = sum(o.get("pnl", 0) for o in t) / 10000 if done else np.nan
        records.append(
            dict(
                dt=d,
                ts_code=c,
                promoted=promoted,
                known=t[-1]["day"] if done else None,
                net=net,
                damage=max(-net, 0) if done and r.touch and not r.seal else np.nan,
            )
        )
    y = x.merge(pd.DataFrame(records), on=["ts_code", "dt"], validate="1:1")
    lag = reg.rename(columns={"breadth": "market_breadth", "decision": "dt"})
    y = y.merge(lag[["dt", *FEATURES[len(ENTRY) :]]], on="dt", validate="m:1")
    return y.sort_values(["dt", "ts_code"]).reset_index(drop=True)


def training(x, target, known, cut):
    return x[(x.dt < cut) & (x[known].fillna("99999999") < cut) & x[target].notna()]


def fit(x):
    folds = []
    for month, test in x[x.dt >= START].groupby(x.dt.str[:6]):
        for target, known in [
            ("net", "known"),
            ("damage", "known"),
            ("promoted", "next_day"),
        ]:
            tr = training(x, target, known, month + "01")
            assert len(tr) >= 50 and tr[known].max() < test.dt.min()
            clf = target == "promoted"
            cls = lgb.LGBMClassifier if clf else lgb.LGBMRegressor
            m = cls(
                n_estimators=65,
                num_leaves=8,
                min_child_samples=60,
                learning_rate=0.045,
                reg_lambda=10,
                deterministic=True,
                force_col_wise=True,
                random_state=42,
                n_jobs=3,
                verbosity=-1,
            )
            m.fit(tr[FEATURES], tr[target])
            x.loc[test.index, "p_" + target] = (
                m.predict_proba(test[FEATURES])[:, 1]
                if clf
                else m.predict(test[FEATURES])
            )
            x.loc[test.index, "avg_" + target] = tr[target].mean()
            folds.append(
                dict(month=month, target=target, last=tr[known].max(), n=len(tr))
            )
    pd.DataFrame(folds).to_csv(OUT / "folds.csv", index=False)
    z = x[x.dt >= START].copy()
    z.to_parquet(OUT / "predictions.parquet", index=False)
    metrics = []
    for t in ["net", "damage", "promoted"]:
        a = z.dropna(subset=[t])
        print(
            t,
            len(a),
            a[t].mean(),
            a["p_" + t].corr(a[t], method="spearman"),
            roc_auc_score(a[t], a["p_" + t]) if t == "promoted" else "",
        )
        metrics.append(
            dict(
                target=t,
                n=len(a),
                mean=a[t].mean(),
                rank_ic=a["p_" + t].corr(a[t], method="spearman"),
                auc=roc_auc_score(a[t], a["p_" + t]) if t == "promoted" else np.nan,
            )
        )
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    return z


def plans(z):
    # Use only observable columns and out-of-time scores. Do not condition picks on fills.
    z = z[
        [
            "dt",
            "ts_code",
            "p_net",
            "p_promoted",
            "p_damage",
            "avg_promoted",
            "avg_damage",
        ]
    ].copy()
    positive = z.p_net > 0
    strong = z.p_promoted > z.avg_promoted
    safe = z.p_damage < z.avg_damage
    for name, mask in [
        ("net", positive),
        ("promotion", positive & strong),
        ("damage", positive & safe),
        ("both", positive & safe & strong),
    ]:
        ranked = z[mask].sort_values(["p_net", "ts_code"], ascending=[False, True])
        for count in [1, 3]:
            yield name + str(count), ranked.groupby("dt").head(count).groupby(
                "dt"
            ).ts_code.apply(list).to_dict()


def account(env, picks, policy=Policy(), capital=50000, omit=0, gate=True, rule="veto"):
    days, m, p, preds, risk = env
    v, t = replay(days, m, p, picks, risk, preds, policy, rule, gate, capital)
    v = pd.DataFrame(v)
    t = pd.DataFrame(t)
    pnl = (
        t[t.side == "sell"]
        .groupby(["entry", "code"])
        .pnl.sum(min_count=1)
        .dropna()
        .sort_values(ascending=False)
    )
    if omit:
        skip = set(pnl.index[:omit])
        reduced = {d: [c for c in cs if (d, c) not in skip] for d, cs in picks.items()}
        return account(env, reduced, policy, capital, 0, gate, rule)
    half = v.groupby(
        v.day.str[:4] + (v.day.str[4:6] > "06").astype(int).astype(str)
    ).equity.last()
    ret = half / half.shift(fill_value=capital) - 1
    result = dict(
        total=v.equity.iloc[-1] / capital - 1,
        dd=v.dd.min(),
        first=ret.iloc[0],
        second=ret.iloc[1],
        third=ret.iloc[2],
        trades=len(pnl),
        win=(pnl > 0).mean(),
        exposure=(1 - v.cash / v.equity).mean(),
        fees=t.fee.sum(),
        top=pnl.head(1).sum(),
        open_end=v.positions.iloc[-1],
        stale=v.stale.sum(),
    )
    return result, v, t


def strength_filter(x, frozen, threshold=0.07):
    # Include the exact boundary despite binary rounding in last/pre_close - 1.
    ok = x.gain.ge(threshold - 1e-10)
    eligible = set(zip(x.dt[ok], x.ts_code[ok]))
    return {d: [c for c in codes if (d, c) in eligible] for d, codes in frozen.items()}


def refinements(z, frozen, x):
    for pct in (6, 6.5, 7, 7.5, 8):
        yield f"gain{pct}", strength_filter(x, frozen, pct / 100)

    for name, mask in [
        ("momentum", z.ret20 > 0),
        ("reopen", z.open_times > 0),
        ("promote", z.p_promoted > z.avg_promoted),
        ("low_damage", z.p_damage < z.avg_damage),
        ("better_net", z.p_net > z.avg_net),
    ]:
        eligible = set(zip(z.dt[mask], z.ts_code[mask]))
        yield name, {
            d: [c for c in codes if (d, c) in eligible] for d, codes in frozen.items()
        }


def scored_entries(x, out, *, refit_all=False):
    from dh.research.four_models import train, PRIOR
    from dh.research.walk_account import FEATURES as prior_cols

    early = x.copy() if refit_all else x[x.dt < "20260101"].copy()
    t = pd.read_parquet(PRIOR / "research_936.parquet").rename(
        columns={"buy_day": "dt"}
    )
    if not refit_all:
        t = t[t.dt < "20260101"].copy()
    folds = []
    train(
        t,
        "label",
        prior_cols + ["gain", "strength", "amplitude", "from_open", "recent_value"],
        "known",
        folds,
        start=START,
        out=out,
    )
    early = (
        early.drop(columns="prior_score")
        .merge(t[["dt", "ts_code", "p_label"]], on=["dt", "ts_code"], validate="1:1")
        .rename(columns={"p_label": "prior_score"})
    )
    for label, known in [("seal", "dt"), ("break", "dt"), ("premium", "next_day")]:
        train(early, label, ENTRY, known, folds, start=START, out=out)
    pd.DataFrame(folds).to_csv(out / "early_folds.csv", index=False)
    if refit_all:
        return early[early.dt >= START].reset_index(drop=True)
    z = pd.concat([early[early.dt >= START], x[x.dt >= "20260101"]], ignore_index=True)
    return z


def relative(x, frozen):
    from dh.research.four_models import selections
    z = scored_entries(x, OUT)
    assert selections(z, START)["combined"] == frozen
    rank = z.groupby("dt").prior_score.rank(method="min", ascending=False, pct=True)
    ok = (
        (z.p_seal > z.ref_seal)
        & (z.p_break < z.ref_break)
        & (z.p_premium > 0)
        & (z.gain >= 0.07 - 1e-10)
    )
    # Allow top decile candidates even on days with a negative absolute forecast.
    ranked = z[ok & ((z.prior_score > 0) | (rank <= 0.1))].sort_values(
        ["prior_score", "ts_code"], ascending=[False, True]
    )
    return ranked.groupby("dt").head(5).groupby("dt").ts_code.apply(list).to_dict()


def run():
    d, m, p, preds, risk, x, r = prepare()
    z = fit(labels(d, m, p, x, r))
    env = ([day for day in d if day >= START], m, p, preds, risk)
    old = pd.read_csv(OLD / "continuous_1_veto_orders.csv", dtype={"day": str})
    frozen = old[old.side == "buy"].groupby("day").code.apply(list).to_dict()
    rows = []
    for name, picks in [
        ("old", frozen),
        *plans(z),
        *refinements(z, frozen, x),
        ("relative", relative(x, frozen)),
    ]:
        result, v, t = account(env, picks)
        if name == "old":
            assert np.allclose(
                v.equity, pd.read_csv(OLD / "continuous_1_veto_nav.csv").equity
            )
        v.to_csv(OUT / (name + "_nav.csv"), index=False)
        t.to_csv(OUT / (name + "_orders.csv"), index=False)
        for k in [1, 3]:
            result["omit" + str(k)] = account(env, picks, omit=k)[0]["total"]
        rows.append(dict(plan=name, **result))
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "summary.csv", index=False)
    print(a.round(4).to_string(index=False))
    test = strength_filter(x, frozen)
    stress = []
    for label, kw in [
        ("base", {}),
        ("10k", dict(capital=10000)),
        ("20k", dict(capital=20000)),
        ("100k", dict(capital=100000)),
        ("adverse", dict(policy=Policy(adverse=True))),
        ("delay", dict(policy=Policy(delay=1))),
        ("slippage", dict(policy=Policy(slippage=0.003))),
        ("thin", dict(policy=Policy(participation=0.001))),
        ("no_gate", dict(gate=False)),
        ("sealed", dict(rule="sealed")),
    ]:
        for name, plan in [("old", frozen), ("gain7", test)]:
            result = account(env, plan, **kw)[0]
            stress.append(dict(plan=name, scenario=label, **result))
    pd.DataFrame(stress).to_csv(OUT / "stress.csv", index=False)
    # Compare to random subsets of the same size from the unsealed original orders.
    pop = [
        (d, c)
        for d, cs in frozen.items()
        if not risk.get(d, True)
        for c in cs
        if (c, d) in p and p[c, d][35].close < m[c, d].up
    ]
    n = sum(c in test[d] for d, c in pop)
    rng = np.random.default_rng(42)
    placebo = []
    for i in range(500):
        subset = {}
        for j in sorted(rng.choice(len(pop), size=n, replace=False)):
            day, code = pop[j]
            subset.setdefault(day, []).append(code)
        nav, _ = replay(env[0], m, p, subset, risk, preds, Policy(), "veto", True)
        placebo.append(nav[-1]["equity"] / 50000 - 1)
    pd.DataFrame(dict(ret=placebo)).to_csv(OUT / "random.csv", index=False)
    report(a.set_index("plan"), pd.DataFrame(stress), n, len(pop), placebo)


def report(table, stress, n, pop, placebo):
    b = table.loc["gain7"]
    t = pd.read_csv(OUT / "gain7_orders.csv")
    lines = [
        "# 首板筛选回测",
        "",
        "2025-07-01 至 2026-12-25，5 万元连续账户。沿用原情绪过滤、分钟成交和保守卖出。所有结果均为扣费后累计收益，未年化。",
        "",
        f"09:35 涨幅至少 7% 组期末 {50000*(1+b.total):,.2f} 元，胜率 {b.win:.2%}，费用 {b.fees:.2f} 元，平均收盘仓位 {b.exposure:.2%}。最大单笔盈利 {b.top:,.2f} 元。门槛在历史诊断后提出，尚无独立验证。",
        "",
        "|方案|累计|最大回撤|2025 下半年|2026 上半年|2026 下半年|交易数|去最大赢家|去前三|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = dict(
        old="上一版",
        momentum="前期涨幅为正",
        reopen="首板开过板",
        promote="晋级分高于均值",
        low_damage="炸板损失低于均值",
        better_net="净收益分高于均值",
        relative="放宽至当日前 10% 或正分，涨幅至少 7%",
    )
    for k, r in table.iterrows():
        name = names.get(
            k, k.replace("gain", "涨幅≥") + "%" if k.startswith("gain") else k
        )
        lines.append(
            f"|{name}|{r.total:+.2%}|{r.dd:.2%}|{r['first']:+.2%}|{r.second:+.2%}|{r.third:+.2%}|{r.trades:.0f}|{r.omit1:+.2%}|{r.omit3:+.2%}|"
        )
    lines += [
        "",
        "net 按预测净收益为正排序，promotion 增加晋级过滤，damage 增加炸板损失过滤，both 同时增加两项。数字代表每天最多选择几只。去赢家测试删除对应信号后重跑账户。",
        "",
        "## 成交和资金压力测试",
        "",
        "|条件|上一版|7% 组|",
        "|---|---:|---:|",
    ]
    labels = dict(
        base="原条件",
        delay="延后一分钟",
        adverse="分钟高买低卖",
        slippage="滑点 0.3%",
        thin="成交量参与率 0.1%",
        no_gate="关闭情绪过滤",
        sealed="仅封板续持",
    )
    for key, g in stress.groupby("scenario", sort=False):
        q = g.set_index("plan").total
        lines.append(f"|{labels.get(key,key+' 元本金')}|{q.old:+.2%}|{q.gain7:+.2%}|")
    count = t[(t.side == "sell") & (t.day >= 20260701) & (t.status == "sell")].shape[0]
    lines += [
        "",
        f"上版通过情绪过滤且 09:35 未封板的 {pop} 个候选中，7% 组保留 {n} 个。随机保留同样数量重跑 {len(placebo)} 次，{np.mean(np.array(placebo)>=b.total):.1%} 的结果达到或超过 7% 组。该比例没有校正多次尝试，不能用来证明有效。",
        "",
        f"7% 组在 2026 下半年仅平仓 {count} 笔。成交仍采用分钟线近似，未接入新增竞价快照。各组订单和净值见同目录的 orders 和 nav 文件。",
    ]
    (OUT / "选股复盘.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
