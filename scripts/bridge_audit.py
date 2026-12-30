"""Diagnostic controls only. Not imported by the free inference path."""

from pathlib import Path
import duckdb as db, pandas as pd, numpy as np

d = Path("D:/vibecoding_project/p1/dragon_hunter_pc/data/derived")
b = Path("../audit_free/hold_free")
o = b.parent / "autopsy"
v = b.parent / "bridge"
base = o / "both"

from dh.free_hold import account as ac, fit, rules
import sys

K = ["ts_code", "dt"]


def pq(p):
    return pd.read_parquet(p)


def moods(cal):
    z = pq(d / "regime_daily.parquet").rename(columns={"trade_date": "dt"})
    z["risk"] = (z.state == "退潮") | ((z.prem_close < 0) & (z.breadth < 0.4))
    result = {}
    for src, x in [
        ("old", z),
        ("em", pq(base / "em/mood.parquet")),
        ("qq", pq(base / "qq/mood.parquet")),
    ]:
        data = (
            cal[["dt", "prev"]]
            .merge(x.rename(columns={"dt": "prev"}), on="prev")
            .set_index("dt")
            .loc["20250701":]
        )
        assert len(data) == 364
        result[src] = data
    fields = "risk temp temp_chg lu ld zha max_lb jj_rate prem_close nuke breadth jj_rate_main".split()
    audit = pd.concat(
        [t[fields].add_prefix(k + "_") for k, t in result.items()], axis=1
    )
    audit["prev"] = result["old"].prev
    audit["state"] = result["old"].state
    audit.to_csv(v / "moods.csv")
    print(
        audit[audit.old_risk != audit.qq_risk][
            [
                "prev",
                "state",
                "old_temp",
                "qq_temp",
                "old_nuke",
                "qq_nuke",
                "old_risk",
                "qq_risk",
            ]
        ]
    )
    return result


def fresh_exit(source):
    folder = v / ("exit_" + source)
    folder.mkdir(exist_ok=True)
    a, x = fit.attach(pq(o / "industry/boards.parquet"), fit.pool_rows())
    mood = pq(base / source / "mood.parquet").rename(columns={"dt": "prev"})
    x = x.merge(mood, on="prev", validate="m:1")
    fit.labels(a, x, o / "industry")
    for month, g in x[x.dt >= "20250701"].groupby(x.dt.str[:6]):
        cut = month + "01"
        tr = x[(x.dt < cut) & (x.nxt.fillna("99999999") < cut) & x.exit.notna()]
        fit.fit_model(folder, month, "exit", tr, fit.EXIT, tr.exit)
        x.loc[g.index, "p_exit"] = fit.score(folder, month, "exit", g)
    x[x.dt >= "20250701"][K + ["p_exit"]].to_parquet(
        folder / "exit.parquet", index=False
    )


def setups():
    cal = pq(base / "cal.parquet")
    h = pq(base / "history.parquet")
    days = cal[cal.dt >= "20250701"].dt.tolist()
    moods_all = moods(cal)
    flags = ac.gates(h, pq(base / "index.parquet"), cal)
    fb = {s: pq(base / s / "first.parquet") for s in ["qq", "em"]}
    fb["old"] = pq(o / "cached/first.parquet").rename(
        columns={"prior_score": "p_prior"}
    )
    fb["old"] = fb["old"][fb["old"].dt >= "20250701"]
    m0 = pq(o / "full/morning.parquet")
    m = {
        "old": m0.sort_values(
            ["dt", "leader", "ts_code"], ascending=[True, False, True]
        ).drop_duplicates("dt"),
        "new": rules.select(
            rules.from_snapshot(pq(base / "morning.parquet").query("dt>='20250701'")),
            "surge",
        ),
    }
    c = pq(o / "cached/pred.parquet")
    late = {
        "old": c[c.decision == 60].rename(
            columns={"fill": "p_fill", "loss": "p_loss", "profit": "p_profit"}
        ),
        "new": pq(base / "breakout/ten.parquet"),
    }
    for key in "common gap vr price size target feb".split():
        z = pq(v / key / "pred.parquet")
        late[key] = z[z.decision == 60].rename(
            columns={"fill": "p_fill", "profit": "p_profit", "loss": "p_loss"}
        )
    for (
        key
    ) in "order labels amount float turn return20 rounding returns cross features keys".split():
        fb[key] = pq(v / key / "first.parquet")
    sector = pq(d / "integrated/market.parquet").set_index("dt").breadth_median
    u = pq(d / "v14_risk_chips.parquet")
    from dh.research.integrated import RISK
    from dh.research.leader_v14 import minefield_mask

    ok = u[RISK].notna().all(axis=1) & minefield_mask(u)
    clean = pd.MultiIndex.from_frame(u.loc[ok, K])
    e = pq(b.parent / "route_b/events.parquet")
    e["dt"] = e.prev.map(dict(zip(cal.prev, cal.dt)))
    pool = fit.pool_rows()
    heights, roles = {}, {}
    for key, feed in [("qq", None), ("em", pool)]:
        heights[key], roles[key] = ac.board_info(h, cal, feed, False)
    market = db.sql(
        """select trade_date,ts_code,industry,limit_times,first_time,fd_amount,float_mv from 'E:/tigerboard_data/clean/limit_list_d.parquet' where "limit"='U' and trade_date between '20250205' and '20261225'"""
    ).df()
    from dh.research.portfolio import leaders

    board = leaders(market, cal.dt.tolist())
    roles["old"] = {(r.ts_code, r.decision): r.role for r in board.itertuples()}
    heights["old"] = {
        (r.ts_code, r.trade_date): r.limit_times
        for r in market.itertuples()
        if r.ts_code.startswith(("00", "60"))
    }
    roles["flat"] = {}
    z = pq(o / "full/exit/exit.parquet").dropna(subset=["score"])
    exits = {"old": {(r.ts_code, r.decision): r.score for r in z.itertuples()}}
    for key in ["qq", "em", "swap"]:
        data = pq((v / "exit_qq" if key == "swap" else base / key) / "exit.parquet")
        exits[key] = {(r.ts_code, r.dt): r.p_exit for r in data.itertuples()}
    sets = {}

    def case(
        name,
        first="old",
        morning="old",
        ten="old",
        width="old",
        veto="old",
        scope=True,
        adj="old",
        role="old",
        height="old",
        risk="old",
        sell="old",
        breadth="old",
    ):
        f = flags.copy()
        if width == "old":
            f["wide"] = sector
        if width == "sw":
            f["wide"] = f.groups
        f["risk"] = moods_all[risk].risk
        f["breadth"] = moods_all[breadth].breadth
        p = ac.plans(fb[first], m[morning], late[ten], f, original=scope)
        if veto == "old":
            p = p[p.decision.eq(0) | pd.MultiIndex.from_frame(p[K]).isin(clean)]
        elif veto:
            events = e[list(veto)]
            bad = pd.MultiIndex.from_frame(e.loc[events.any(axis=1), K])
            p = p[p.decision.eq(0) | ~pd.MultiIndex.from_frame(p[K]).isin(bad)]
        sets[name] = (p, f, heights[height], roles[role], exits[sell], adj)

    opt = {}

    def step(name, **params):
        opt.update(params)
        case(name, **opt)

    step("A00")
    step("A01", adj="chain")
    step("A02", breadth="qq")
    step("A03", role="em")
    step("A04", height="em")
    step("A05", risk="em")
    step("A06", risk="qq")
    step("A07", sell="em")
    step("A08", sell="swap")
    step("A09", sell="qq")
    step("A10", width="sw")
    step("A11", width="stocks")
    step("A12", veto=None)
    step("A13", morning="new")
    for i, key in enumerate("common gap vr price size target feb".split()):
        step(f"A13{chr(97+i)}", ten=key)
    step("A14", ten="new")
    for i, key in enumerate(
        "order labels amount float turn return20 rounding returns cross features keys".split()
    ):
        step(f"A14{chr(97+i)}", first=key)
    step("A15", first="em")
    step("A16", height="qq")
    step("A17", role="qq")
    step("A18", first="qq")
    step("B", scope=False)
    for src in ["qq", "em"]:
        for scope in [False, True]:
            for width in ["stocks", "sw"]:
                k = f"{src}_{int(scope)}_{width}"
                args = dict(
                    opt,
                    first=src,
                    scope=scope,
                    width=width,
                    role=src,
                    height=src,
                    risk=src,
                    sell=src,
                )
                case(k, **args)
                case(k + "_flat", **dict(args, role="flat"))
    for mask in [
        ("discount",),
        ("reduced",),
        ("abnormal",),
        ("discount", "reduced", "abnormal"),
    ]:
        case("B_" + "_".join(mask), **dict(opt, veto=mask))
    case("B_em_role", **dict(opt, role="em"))
    case("B_em_first", **dict(opt, first="em"))
    case("B_em_risk", **dict(opt, risk="em"))
    case("B_em_sell", **dict(opt, sell="em"))
    from dh.free_v2.portfolio import veto as apply_mask

    state = v / "state"
    raw = pq(state / "before.parquet")
    sf = sets["qq_0_sw"]
    pd.testing.assert_frame_equal(
        raw.reset_index(drop=True), sf[0].reset_index(drop=True)
    )
    for mask in ["discount", "reduced", "abnormal"]:
        sets["sw_" + mask] = (
            apply_mask(raw, pq(state / "events.parquet"), cal, [mask]),
            *sf[1:],
        )
    for key in ["V2", "confirm"]:
        if (state / (key + ".parquet")).exists():
            sets[key] = (pq(state / (key + ".parquet")), *sf[1:])
    case("sw_feb", **dict(opt, width="sw", ten="feb"))
    sets["V2_feb"] = (
        apply_mask(sets["sw_feb"][0], pq(state / "events.parquet"), cal),
        *sf[1:],
    )
    for src in ["qq", "em"]:
        for ten in ["new", "feb"]:
            name = f"{src}_split_{ten}"
            case(
                name,
                **dict(
                    opt,
                    scope=True,
                    width="sw",
                    ten=ten,
                    first=src,
                    role=src,
                    height=src,
                    risk=src,
                    sell=src,
                ),
            )
            sets[name] = (
                apply_mask(sets[name][0], pq(state / "events.parquet"), cal),
                *sets[name][1:],
            )
    for field in ["first", "ten", "risk", "sell", "height", "role"]:
        args = dict(opt, scope=True, width="sw", ten="feb")
        args[field] = "old"
        case("shadow_" + field, **args)
        sets["shadow_" + field] = (
            apply_mask(sets["shadow_" + field][0], pq(state / "events.parquet"), cal),
            *sets["shadow_" + field][1:],
        )
    for path in sorted(state.glob("policy_*.parquet")):
        sets[path.stem] = (pq(path), *sf[1:])
    return h, days, sets


if __name__ == "__main__" and "train" in sys.argv:
    fresh_exit("qq")


def replay():
    h, days, sets = setups()
    ref = pd.read_csv(
        o / "cached/no_chips_auction/leader_plain_late_normal_orders.csv",
        dtype={"entry": str},
    )
    a = sets["A00"][0]
    keyset = lambda x: set(zip(x.ts_code, x.dt))
    buys = ref[ref.side == "buy"]
    print(
        "A diff",
        len(a),
        len(buys),
        list(keyset(a) ^ set(zip(buys.code, buys.entry)))[:10],
    )
    needed = pd.concat([t[0] for t in sets.values()]).drop_duplicates(K)
    windows = pd.DataFrame(
        [
            (r.ts_code, day)
            for r in needed.itertuples()
            for day in days[days.index(r.dt) : days.index(r.dt) + 16]
        ],
        columns=K,
    ).drop_duplicates()
    paths = {}
    with ac.db() as c:
        c.register("w", windows)
        c.read_parquet(
            [str(base / f"{k}.parquet") for k in ("bars", "execution66")]
        ).create_view("bars")
        for r in (
            c.execute("select * from bars semi join w using(ts_code,dt)")
            .df()
            .itertuples()
        ):
            paths.setdefault((r.ts_code, r.dt), {})[r.minute_no] = r
        c.register("history", h)
        q = c.execute(
            """with s as (select ts_code,dt,close,adj,below,up_limit,down_limit,adj_factor,close*adj_factor px from history h join 'E:/tigerboard_data/clean/adj_factor.parquet' j using(ts_code) where dt=trade_date),t as (select *,px<avg(px) over(partition by ts_code order by dt rows between 4 preceding and current row) old_below from s) select * from t semi join w using(ts_code,dt)"""
        ).df()
    markets = {}
    for name, adj, below in [
        ("old", "adj_factor", "old_below"),
        ("chain", "adj", "below"),
    ]:
        markets[name] = (
            {
                (r.ts_code, r.dt): ac.Bar(
                    r.close, getattr(r, adj), r.up_limit, r.down_limit, 0, 0, 0, 0
                )
                for r in q.itertuples()
            },
            set(zip(q.ts_code[q[below]], q.dt[q[below]])),
        )
    results = []
    for name, (plan, f, heights, roles, exits, adj) in sets.items():
        market, below = markets[adj]
        for scenario in ["normal", "stress", "omit5", "restart2026"]:
            info, nav, t = ac.simulate(
                (
                    days
                    if scenario != "restart2026"
                    else [k for k in days if k >= "20260101"]
                ),
                market,
                paths,
                plan,
                f,
                heights,
                roles,
                below,
                exits,
                stress=scenario == "stress",
                omit=omit if scenario == "omit5" else (),
            )
            if scenario == "normal":
                omit = set(
                    t[t.side == "sell"]
                    .groupby(["entry", "code"])
                    .pnl.sum()
                    .nlargest(5)
                    .index
                )
                print(name, round(info["ret"] * 100, 4), info["trades"])
                t.to_csv(v / f"{name}_orders.csv", index=False)
                plan.to_csv(v / f"{name}_plan.csv", index=False)
            if name in ["A00", "B"] and scenario in ["normal", "stress"]:
                nav.to_csv(v / f"{name}_{scenario}_nav.csv", index=False)
            results.append(
                dict(step=name, case=scenario, equity=nav.equity.iloc[-1], **info)
            )
    table = pd.DataFrame(results)
    table["delta"] = (
        table.groupby("case").equity.diff().where(table.step.str.match("^A[0-9]|^B$"))
    )
    np.testing.assert_allclose(
        table[["pnl1", "pnl2", "pnl3"]].sum(axis=1), table.equity - 50000, atol=0.001
    )
    assert not table.stale.sum() and not table.open_end.sum()
    audited = pd.read_csv(v / "state/audit.csv").rename(columns={"source": "step"})
    idx = ["step", "case"]
    pd.testing.assert_frame_equal(
        table[table.step.str.startswith("policy_")]
        .set_index(idx)[audited.columns[2:]]
        .sort_index(),
        audited.set_index(idx).sort_index(),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-7,
    )
    for key, prior in [
        ("qq_0_sw", "B"),
        ("V2", "qq_0_sw"),
        ("confirm", "V2"),
        ("qq_split_new", "V2"),
        ("qq_split_feb", "qq_split_new"),
        ("policy_feb_1_1", "qq_split_feb"),
    ]:
        mask = table.step == key
        table.loc[mask, "delta"] = table.loc[mask, "equity"] - table.loc[
            mask, "case"
        ].map(table[table.step == prior].set_index("case").equity)
    table.to_csv(v / "bridge.csv", index=False)
    for name, root, prefix in [
        ("A00", o / "cached/no_chips_auction", "leader_plain_late_"),
        ("B", base / "qq", ""),
    ]:
        for scenario in ["normal", "stress"]:
            old = pd.read_csv(root / f"{prefix}{scenario}_nav.csv")
            new = pd.read_csv(v / f"{name}_{scenario}_nav.csv")
            np.testing.assert_allclose(old.equity, new.equity, rtol=1e-10, atol=1e-7)
        old = pd.read_csv(root / f"{prefix}normal_orders.csv")
        new = pd.read_csv(v / f"{name}_orders.csv")
        cols = ["day", "code", "entry", "side", "status", "qty", "amount", "pnl"]
        pd.testing.assert_frame_equal(
            old[cols], new[cols], check_dtype=False, atol=1e-7, rtol=1e-10
        )


if __name__ == "__main__" and "run" in sys.argv:
    replay()
