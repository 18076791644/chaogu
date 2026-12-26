"""Research baseline. Run with PYTHONPATH=src, python -m dh.research.walk_account."""

import numpy as np
import pandas as pd
import lightgbm as lgb
from dh.data.duck import connect, src, DERIVED_DIR
from dh.candidates.pools import load_pool_features, add_first_board_rank
from dh.sim.account import Bar, outcome, simulate

FEATURES = [
    "first_time_min",
    "open_times",
    "fd_ratio",
    "turnover_ratio",
    "float_mv",
    "close",
    "vol_ratio_5d",
    "ret20",
    "gap_open_pct",
    "cnt_u_60d",
    "winner_rate",
    "chip_conc",
    "auc_ratio",
    "is_yizi",
    "pct_chg",
    "amount",
]
START = "20240729"
END = "20261225"
TEST = "20250201"


def panel():
    cache = DERIVED_DIR / "open_vwap_202407_202612.parquet"
    if not cache.exists():
        from dh.sim.backtest_1m import build_open_vwap_cache

        build_open_vwap_cache(connect())
    with connect(4) as c:
        days = [
            r[0]
            for r in c.execute(
                f"""select cal_date from {src('trade_cal')}
          where exchange='SSE' and is_open=1 and cal_date between ? and ? order by 1""",
                [START, END],
            ).fetchall()
        ]
        c.read_parquet(str(cache)).create_view("minutes")
        bars = c.execute(
            f"""select d.ts_code, d.trade_date,d.close,a.adj_factor,
               l.up_limit,l.down_limit,v.open_vwap,v.min_low,v.max_high,coalesce(v.n_bars,0)
            from {src('daily')} d
            left join {src('stk_limit')} l using(ts_code,trade_date)
            left join {src('adj_factor')} a using(ts_code,trade_date)
            left join minutes v using(ts_code,trade_date)
            where d.trade_date between ? and ? and (d.ts_code like '60%.SH' or d.ts_code like '00%.SZ')
            """,
            [START, END],
        ).fetch_df()
    if bars.duplicated(["ts_code", "trade_date"]).any() or set(days) != set(
        bars.trade_date
    ):
        raise ValueError("日线键重复或交易日未覆盖")
    market = {
        (code, date): Bar(*values)
        for code, date, *values in bars.itertuples(index=False, name=None)
    }
    del bars
    events = load_pool_features()
    fb = events.query(
        "market=='主板' and not is_st and limit_type=='U' and limit_times==1"
    ).copy()
    fb = add_first_board_rank(fb[fb.trade_date.isin(days[:-1])])
    fb = (
        fb[["trade_date", "ts_code", "fb_rank_v2", *FEATURES]]
        .sort_values(["trade_date", "ts_code"])
        .reset_index(drop=True)
    )
    if fb.duplicated(["trade_date", "ts_code"]).any():
        raise ValueError("首板重复")
    fb[FEATURES] = fb[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
    idx = {d: i for i, d in enumerate(days)}
    fb["buy_day"] = fb.trade_date.map(dict(zip(days, days[1:])))
    fb["label"], fb["known"] = zip(
        *(outcome(r.ts_code, idx[r.trade_date], days, market) for r in fb.itertuples())
    )
    return days, market, fb


def train_mask(fb, cut):
    return (
        (fb.trade_date < cut)
        & fb.known.notna()
        & (fb.known.fillna("") < cut)
        & fb.label.notna()
    )


def predict(fb, out):
    splits = []
    for month, sub in fb[fb.trade_date >= TEST].groupby(fb.trade_date.str[:6]):
        cut = month + "01"
        train = fb.loc[train_mask(fb, cut)]
        if len(train) < 500:
            raise ValueError("训练样本不足")
        model = lgb.LGBMRegressor(
            n_estimators=80,
            learning_rate=0.04,
            num_leaves=12,
            min_child_samples=100,
            reg_lambda=5,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model.fit(train[FEATURES], train.label)
        fb.loc[sub.index, "pred"] = model.predict(sub[FEATURES])
        splits.append(
            dict(
                month=month,
                n_train=len(train),
                last_exit=train.known.max(),
                n_test=len(sub),
            )
        )
    pd.DataFrame(splits).to_csv(out / "folds.csv", index=False)
    model.booster_.save_model(str(out / "last_fold.txt"))
    test = fb.loc[fb.trade_date >= TEST].copy()
    test.to_parquet(out / "signals.parquet", index=False)
    return test


def run():
    out = DERIVED_DIR / "account_v1"
    out.mkdir(parents=True, exist_ok=True)
    days, market, fb = panel()
    print("首板", len(fb), "可结算标签", fb.label.notna().sum(), flush=True)
    test = predict(fb, out)
    dates = [d for d in days if d >= test.buy_day.min()]
    rows = []
    for strategy, field, ascending in [
        ("rule", "fb_rank_v2", True),
        ("model", "pred", False),
        ("positive", "pred", False),
    ]:
        subset = test if strategy != "positive" else test[test.pred > 0]
        subset = subset.dropna(subset=[field])
        picks = (
            subset.sort_values([field, "ts_code"], ascending=[ascending, True])
            .groupby("buy_day")
            .ts_code.apply(lambda x: list(x.iloc[:5]))
            .to_dict()
        )
        for capital in [10000, 20000, 50000, 100000]:
            nav, tr = simulate(dates, market, picks, capital)
            free, _ = simulate(dates, market, picks, capital, costs=False)
            nav = pd.DataFrame(nav)
            ledger = pd.DataFrame(
                tr,
                columns=[
                    "day",
                    "code",
                    "side",
                    "status",
                    "held",
                    "entry",
                    "px",
                    "qty",
                    "fee",
                    "pnl",
                    "cash",
                ],
            )
            nav.to_csv(out / f"{strategy}_{capital}_nav.csv", index=False)
            ledger.to_csv(out / f"{strategy}_{capital}_orders.csv", index=False)
            sells = ledger[ledger.status == "sell"]
            rows.append(
                dict(
                    strategy=strategy,
                    capital=capital,
                    closed=len(sells),
                    frictionless=free[-1]["equity"] / capital - 1,
                    fees=ledger.fee.sum(),
                    wins=(sells.pnl > 0).mean(),
                    total_return=nav.equity.iloc[-1] / capital - 1,
                    drawdown=nav.drawdown.min(),
                    open_count=nav.positions.iloc[-1],
                    deferred=len(
                        ledger[(ledger.side == "sell") & (ledger.status != "sell")]
                    ),
                    blocked=(ledger.status == "locked_up").sum(),
                    stale=nav.stale.sum(),
                    exposure=(1 - nav.cash / nav.equity).mean(),
                )
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    make_report(out, summary, test, dates)
    print(dates[0], dates[-1], len(dates))
    print(summary.to_string(index=False))


def make_report(out, summary, test, dates):
    labels = {
        "rule": "首板 v0.2",
        "model": "模型前五",
        "positive": "模型预测为正且前五",
    }
    lines = [
        "# 沪深主板首板策略账户复测",
        "",
        f"模拟账户区间 {dates[0]} 至 {dates[-1]}，共 {len(dates)} 个交易日。以下均为累计收益，未年化。",
        (
            "本轮三种选股规则在四档本金下均亏损。去掉交易费用和滑点后仍全部亏损。"
            if (summary.total_return.lt(0) & summary.frictionless.lt(0)).all()
            else "结果见下表。"
        ),
        "",
        "| 本金 | 规则 | 已平仓 | 胜率 | 期末权益 | 累计收益 | 最大回撤 | 零成本重跑 | 期末持仓数 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary.sort_values("capital", kind="stable").itertuples():
        lines.append(
            f"| {r.capital:,} | {labels[r.strategy]} | {r.closed} | {r.wins:.2%} | {r.capital*(1+r.total_return):,.2f} | {r.total_return:.2%} | {r.drawdown:.2%} | {r.frictionless:.2%} | {r.open_count} |"
        )
    lines.extend(
        [
            "",
            "## 模型有没有高估收益？",
            "",
            "仅取预测为正、每日排名前五且按固定一万元能买入并完成卖出的信号。这里不施加组合资金限制。",
            "",
            "| 信号年份 | 样本数 | 平均预测 | 模拟每笔平均净收益 |",
            "|---|---:|---:|---:|",
        ]
    )
    pos = (
        test[test.pred > 0]
        .sort_values(["pred", "ts_code"], ascending=[False, True])
        .groupby("buy_day")
        .head(5)
        .dropna(subset=["label"])
    )
    for year, g in pos.groupby(pos.trade_date.str[:4]):
        lines.append(
            f"| {year} | {len(g)} | {g.pred.mean():.3%} | {g.label.mean():.3%} |"
        )
    lines.extend(
        [
            "",
            "## 方法与限制",
            "",
            "- 仅用当日收盘后可得的首板特征。训练起点为 2024-07-29，按信号月扩展训练，只用此前已平仓的一万元交易标签。未成交或未结算样本不参与训练，模型未预测能否成交。",
            "- 次日 09:31 至 09:35 按五根有效分钟线的成交额除以成交量模拟买入，下一交易日同窗口卖出。封涨停跳过，封跌停、缺行情或价格异常则顺延。五分钟内开板不保证真实成交。",
            "- 五个等额仓位，按上一日权益分配，买入按百股取整。卖出资金与仓位不在同一窗口复用，未成交不补单。未平仓按收盘价估值，缺价沿用上次估值。复权因子近似处理权益变动。",
            "- 模拟参数为双边滑点千分之一且向不利方向取整至分，佣金万分之二点五且最低五元，双边过户费十万分之一，卖出印花税万分之五。零成本重跑也去掉滑点，余额和后续持仓会随之变化。",
            "- 交易记录 orders.csv 的 held 为实际持有交易日数，nav.csv 为每日净值。signals.parquet 内 label、known 为事后信息，不得用于当期排序。",
            "- 使用本地已有日线、首板事件与开盘分钟缓存。未依赖新下载的动态竞价。未核验所有历史成分、退市与数据修订时点，滚动测试区间此前已被研究过，不能视为全新盲测。",
        ]
    )
    (out / "报告.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
