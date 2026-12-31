"""Retrospective paired diagnostics on frozen Dragon V2. No production writes."""

from pathlib import Path
import sys, hashlib, json
import numpy as np
import pandas as pd
from paid_open_fetch import ROOT, RAW
from dv2_fit import BASE, CONF, NAMES, pick, sentiment, bounds
from dv2_raw import ROOT as V2
from dv2_account import Engine
from dragon_data import DATA, DEV, TEST, LOCK, END, conn
from dragon_account import report
from dragon_accept import detail

AU = ["auc_share", "auc_rel5"]
BOARD = ["seal_cash", "real_first", "real_last", "real_reopen"]
FLOW = ["listed", "board_net", "inst", "big_flow", "winner", "spread"]
GROUP = {
    "A": [],
    "B": AU,
    "C": BOARD,
    "D": FLOW,
    "E": AU + BOARD + FLOW,
    "F": AU + BOARD,
    "R": AU,
}
KEY = ["ts_code", "dt"]
DOC = Path("docs/dragon-v2-paid")


def audit():
    rows = []
    for d in ["20261230", "20261231"]:
        a = pd.read_parquet(RAW / f"{d}.parquet")
        b = pd.read_parquet(
            f"D:/vibecoding_project/p1/dragon_hunter_pc/data/auction/snapshots/{d}/092506.parquet"
        )
        b = b[b.ts_code.str.startswith(("00", "60"))]
        valid = b[(b.volume > 0) & b.quote_time.between(d + "092500", d + "092506")]
        z = a.merge(valid, on="ts_code", validate="1:1")
        rows.append(
            dict(
                dt=d,
                returned=len(b),
                paid_positive=int(
                    (a.ts_code.str.startswith(("00", "60")) & a.vol.gt(0)).sum()
                ),
                price_tick_equal=int((z.price_x.round(2) == z.open.round(2)).sum()),
                fresh_positive=len(valid),
                matched=len(z),
                price_equal=sum(z.price_x.eq(z.open)),
                vol_99=sum((z.vol - 100 * z.volume).abs() <= 99),
                amount_1=sum((z.amount - z.amount_yuan).abs() <= 1),
            )
        )
    return pd.DataFrame(rows)


def extras(keys, end):
    with conn() as c:
        c.register("want", keys)
        for k in [
            "limit_list_d",
            "top_list",
            "top_inst",
            "moneyflow",
            "cyq_perf",
            "trade_cal",
        ]:
            c.read_parquet(str(DATA / "clean" / f"{k}.parquet")).create_view(k)
        files = sorted(str(p) for p in RAW.glob("*.parquet") if p.stem <= end)
        c.read_parquet(files).create_view("a")
        missing = c.execute(
            """select cal_date from trade_cal where exchange='SSE' and is_open=1
         and cal_date between '20250116' and ? except select distinct trade_date from a""",
            [end],
        ).fetchall()
        if missing:
            raise ValueError(("missing", missing[:8], len(missing)))
        return c.execute(
            """
        with cal as (select cal_date trade_date,row_number() over(order by cal_date) i from trade_cal
          where exchange='SSE' and is_open=1),
        ac as (select a.ts_code,a.trade_date dt,a.price,a.vol,a.amount,
          case when count(*) over w=5 and min(i) over w=i-5 then avg(vol) over w end base5
          from a join cal using(trade_date) where vol>0 and amount>0 and price>0 and abs(price*vol-amount)<=greatest(1,0.0001*amount)
          window w as (partition by ts_code order by trade_date rows between 5 preceding and 1 preceding)),
        board as (select ts_code, trade_date prev,fd_amount,try_cast(first_time as int) ft,
          try_cast(last_time as int) lt,open_times real_reopen from limit_list_d where "limit"='U'),
        li as (select ts_code,trade_date prev,avg(net_amount) net from top_list group by 1,2),
        seats as (select ts_code,trade_date prev,sum(buy-sell) net from
          (select distinct ts_code,trade_date,buy,sell,exalter from top_inst where exalter like '%机构专用%') group by 1,2),
        money as (select ts_code,trade_date prev,(buy_lg_amount+buy_elg_amount-sell_lg_amount-sell_elg_amount)*10000 flow from moneyflow),
        chips as (select ts_code,trade_date prev,winner_rate/100 winner,(cost_85pct-cost_15pct)/nullif(cost_50pct,0) spread from cyq_perf)
        select w.ts_code,w.dt, ac.amount/w.prev_cash auc_share,ln(1+ac.vol/nullif(base5,0)) auc_rel5,
          case when fd_amount is not null then ln(1+greatest(fd_amount,0)/w.prev_cash) end seal_cash,
          (floor(ft/10000)*3600+floor(ft%10000/100)*60+ft%100) real_first,
          (floor(lt/10000)*3600+floor(lt%10000/100)*60+lt%100) real_last,real_reopen,
          (li.net is not null)::int listed,coalesce(li.net,0)/w.prev_cash board_net,coalesce(seats.net,0)/w.prev_cash inst,
          flow/w.prev_cash big_flow,winner,spread
        from want w left join ac using(ts_code,dt) left join board using(ts_code,prev) left join li using(ts_code,prev)
        left join seats using(ts_code,prev) left join money using(ts_code,prev) left join chips using(ts_code,prev)
        """
        ).df()


def features(arm):
    return (
        BASE
        + (
            [v for v in CONF if v not in ["log_ratio30", "share30"]]
            if arm == "R"
            else CONF
        )
        + GROUP[arm]
    )


def ridge(g, u, fields):
    med = g[fields].median().fillna(0)
    v = g[fields].fillna(med)
    mu = v.mean()
    scale = v.std(ddof=0).replace(0, 1)

    def matrix(x):
        return ((x[fields].fillna(med) - mu) / scale).clip(-4, 4).to_numpy(float)

    X = matrix(g)
    y = g.y.to_numpy(float)
    w = np.linalg.solve(X.T @ X + 100 * np.eye(len(fields)), X.T @ (y - y.mean()))
    return matrix(u) @ w + y.mean(), w


def score(x, t, arm, test, logs):
    f = features(arm)
    cuts = ["20250701", "20251001"] + (
        ["20260101", "20260401", "20260701", "20261001"] if test else []
    )
    z = x[x.dt.ge(DEV) & sentiment(x)].copy()
    for cut in cuts:
        g = x[
            bounds(x)
            & x.dt.lt(cut)
            & x.settled.fillna("99999999").lt(cut)
            & x.y.notna()
        ]
        assert g.settled.max() < cut
        end = (pd.Timestamp(cut) + pd.DateOffset(months=3)).strftime("%Y%m%d")
        m = z.dt.between(cut, end, inclusive="left")
        pred, w = ridge(g, z[m], f)
        z.loc[m, "pred"] = pred
        logs.append(
            dict(
                arm=arm,
                minute=t,
                cut=cut,
                n=len(g),
                auc_n=g.auc_share.notna().sum(),
                last=g.settled.max(),
                **dict(zip(f, w)),
            )
        )
    assert z.pred.notna().all()
    return z


def signed():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run(test):
    from dv2_run import verify

    assert verify() == NAMES[3]
    if test:
        lock = json.loads((ROOT / "lock.json").read_text())
        assert (
            lock["code"] == signed()
            and lock["dev"]
            == hashlib.sha256((ROOT / "dev" / "audit.csv").read_bytes()).hexdigest()
        )
    folder = ROOT / ("test" if test else "dev")
    folder.mkdir()

    def save(v, name):
        pd.DataFrame(v).to_csv(
            folder / (name + ".csv"), index=False, lineterminator="\n"
        )

    end = END if test else LOCK
    stages = ["dev", "test"] if test else ["dev"]
    panels = {
        t: pd.concat(
            [pd.read_parquet(V2 / s / f"panel{t}.parquet") for s in stages],
            ignore_index=True,
        )
        for t in [31, 32]
    }
    pool = pd.concat(panels.values(), ignore_index=True).drop_duplicates(KEY)
    more = extras(pool[KEY + ["prev", "prev_cash"]], end)
    engine = Engine(pool, test)
    logs = []
    rows = []
    deals = []
    plans = []
    eligibility = []
    coverage = []
    for t, u in panels.items():
        label = pd.read_parquet(V2 / stages[-1] / f"labels{t}.parquet")
        u = u.merge(more, on=KEY, how="left", validate="1:1").merge(
            label, on=KEY, how="left", validate="1:1"
        )
        assert len(u) == len(panels[t]) and u.dt.max() <= end
        panels[t] = u
        for period, x in u[bounds(u)].groupby(u.dt.str[:4]):
            coverage.append(
                dict(
                    year=period, t=t, n=len(x), **x[AU + BOARD + FLOW].count().to_dict()
                )
            )
    save(coverage, "coverage")
    for arm in GROUP:
        scores = {t: score(x, t, arm, test, logs) for t, x in panels.items()}
        p, g, h = pick(scores, NAMES[3])
        eligible = scores[32].merge(scores[31][KEY], on=KEY, validate="1:1")
        eligible = eligible[bounds(eligible)]
        for start in [TEST, DEV] if test else [DEV]:
            u = eligible[eligible.dt >= start]
            eligibility.append(
                dict(
                    arm=arm,
                    start=start,
                    eligible=len(u),
                    auction_present=u.auc_share.notna().sum(),
                    ratio_present=u.auc_rel5.notna().sum(),
                    positive=len(h[h.dt >= start]),
                    signals=len(p[p.dt >= start]),
                )
            )
        if arm == "A":
            a = pd.read_parquet(
                V2 / "dev/auc_2min_hold.parquet"
                if not test
                else V2 / "accept/plan.parquet"
            )
            assert list(zip(p.dt, p.ts_code)) == list(
                zip(a.dt, a.ts_code)
            ) and np.allclose(a.pred, p.pred)
        if test:
            old = pd.read_csv(ROOT / "dev/plans.csv", dtype={"dt": str})
            assert list(zip(p.dt[p.dt <= LOCK], p.ts_code[p.dt <= LOCK])) == list(
                zip(old.dt[old.arm == arm], old.ts_code[old.arm == arm])
            )
        plans.extend(
            dict(arm=arm, dt=r.dt, ts_code=r.ts_code, pred=r.pred)
            for r in p.itertuples()
        )
        first = list(p.itertuples())
        for start in [TEST, DEV] if test else [DEV]:
            for order in ["solo", "combined"] if test else ["solo"]:
                for stress in [False, True]:
                    meta = dict(arm=arm, start=start, order=order, stress=stress)
                    nav, o = engine.run(first, stress, order=order, start=start)
                    trade = detail(engine, o, nav, first)
                    deals.extend([dict(**meta, **r) for r in trade])
                    rows.append(
                        dict(
                            **meta,
                            **report(nav, o),
                            three=sum(r["streak"] >= 3 for r in trade),
                            four=sum(r["streak"] >= 4 for r in trade),
                            high=sum(r["fill_gain"] >= 0.095 for r in trade),
                        )
                    )
    save(plans, "plans")
    save(eligibility, "eligibility")
    save(logs, "folds")
    save(deals, "trades")
    save(rows, "audit")
    a = pd.DataFrame(rows)
    print(
        a.pivot(index="arm", columns=["start", "order", "stress"], values="ret")
        .round(5)
        .to_string(),
        flush=True,
    )
    if not test:
        s = a.groupby("arm").ret.min()
        with (ROOT / "lock.json").open("x") as f:
            json.dump(
                dict(
                    code=signed(),
                    dev=hashlib.sha256((folder / "audit.csv").read_bytes()).hexdigest(),
                    arms=GROUP,
                    primary="B minus A; paired, no test reselection",
                    best_dev=max(GROUP, key=s.get),
                    selection="highest lower dev return, ties in listed order; research only",
                ),
                f,
                indent=2,
            )
    else:
        save(audit(), "source")
        baseline = pd.read_csv(V2 / "accept/audit.csv")
        for r in a[a.arm == "A"].itertuples():
            v = baseline[
                (baseline.start == int(r.start))
                & (baseline.order == r.order)
                & (baseline.stress == r.stress)
            ].ret.item()
            assert abs(r.ret - v) < 1e-10


if __name__ == "__main__":
    run(sys.argv[1] == "test")
