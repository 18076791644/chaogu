"""Run separately from the PC suite so data root overrides cannot leak."""

import os, tempfile, unittest, time
from pathlib import Path
from unittest.mock import patch, Mock
from datetime import datetime

sandbox = tempfile.TemporaryDirectory()
os.environ["DRAGON_HOME"] = sandbox.name
os.environ["DRAGON_KEY"] = "x" * 48
from runner import *
import api, push, update, state


class Checks(unittest.TestCase):
    def setUp(self):
        with state.db() as c:
            c.execute("delete from alerts")
            c.execute("delete from kv")
        self.client = api.app.test_client()
        self.auth = {"Authorization": "Bearer " + "x" * 48}

    def test_archive_fit_and_replay(self):
        import pandas as pd
        import window_archive as archive
        from dh.live.window_model import features
        dates=pd.bdate_range("2025-01-01",periods=63).strftime("%Y%m%d").tolist()
        codes=[f"60{i:04d}.SH" for i in range(50)]
        x=pd.DataFrame(dict(ts_code=codes,trade_date=dates[-1],price=10.3,open=10.,
                            prev_close=10.,limit_up=11.,p935=10.2,st=False))
        f=features(x)
        f["ts_code"]=codes
        y=x[["ts_code","p935","limit_up","prev_close"]].assign(close=10.5,seal=[True]+[False]*49)
        cal=pd.DataFrame(dict(cal_date=dates,is_open=1))
        with tempfile.TemporaryDirectory() as tmp, patch.object(archive,"ROOT",Path(tmp)), patch.object(
            archive,"SLOTS",(935,)),patch.object(archive,"save_day"),patch.object(
            archive,"frame",return_value=x),patch.object(archive.free_mode,"sessions",return_value=cal),patch.object(
            archive.free_mode,"previous",return_value=(dates[-2],True)):
            for d in dates[:-1]:
                archive.free_mode.save(f,Path(tmp)/"935"/(d+".parquet"))
                archive.free_mode.save(y,Path(tmp)/"labels"/(d+".parquet"))
            archive.nightly(dates[-2])
            self.assertTrue(state.get("window_training")["shadow"])
            archive.observe(dates[-1],935)
            saved=pd.read_parquet(Path(tmp)/"predictions"/(dates[-1]+"-935.parquet"))
            pd.testing.assert_frame_equal(saved,archive.replay(dates[-1],935).reset_index(drop=True))

    def test_lots(self):
        data=dict(code="600743.SH",date="20260408",qty=100,cost=217,version=0)
        def save(**kw):
            return self.client.post("/api/lots",headers=self.auth,json=dict(data,**kw))
        with patch("free_mode.previous",return_value=("20260407",True)),patch("api.day",return_value="20260408"):
            self.assertEqual(save(date="20260409").status_code,400)
            self.assertEqual(save(qty=-1).status_code,400)
            self.assertEqual(save(code="600743.SZ").status_code,400)
            book=save().json
            self.assertEqual(save().status_code,409)
            row=book["rows"][0]
            self.assertEqual(save(id=row["id"],version=1,qty=50).json["rows"][0]["qty"],50)
            self.assertEqual(save(id=row["id"],version=2,qty=0).json["rows"],[])

    def test_window_feed(self):
        from window_feed import record
        stamp=datetime(2026,12,29,14,30,5,tzinfo=CN)
        row=dict(ts_code="600743.SH",source="tencent",price=10.3,prev_close=10.,
                 limit_up=11.,name="sample",open=10.1,quote_time="20261229143002")
        def feed(**fields):
            record(stamp,dict(rows=[dict(row,**fields)],failed=0),[row["ts_code"]])
        feed()
        feed(price=10.2)
        import zlib, json
        with state.db() as c:
            raw = c.execute("select payload from window_inputs where id='202612291430'").fetchone()
            self.assertEqual(json.loads(zlib.decompress(raw[0]))["rows"][0]["price"],10.3)
        self.assertEqual(self.client.get("/api/hold-trace").status_code,401)
        url="/api/windows?date=20261229&key=202612291430"
        self.assertEqual(self.client.get(url).status_code,401)
        item=self.client.get(url,headers=self.auth).json["snapshot"]
        self.assertEqual(item["rows"][0]["price"],10.3)
        for bad in [dict(source="sina"),dict(quote_time="20261229142000"),
                    dict(quote_time="20261229143006")]:
            with self.assertRaises(ValueError):
                feed(**bad)
        with self.assertRaises(ValueError):
            record(stamp,dict(rows=[row],failed=1),[row["ts_code"]])

    def test_window_clock(self):
        for t,name in [(1009,"wrap"),(1010,"quiet"),(1429,"quiet"),(1430,"late"),(1457,"closing")]:
            self.assertEqual(market_phase(t),name)
        for hour,minute,expected in [(10,10,0),(14,29,0),(14,30,1)]:
            stamp=datetime(2026,12,29,hour,minute,tzinfo=CN)
            q=dict(ts_code="600000.SH",price=9,quote_time=stamp.strftime("%Y%m%d%H%M%S"))
            check_rules([dict(code=q["ts_code"],buy=10)], [q], stamp)
            self.assertEqual(len(self.client.get("/api/state",headers=self.auth).json["events"]),expected)

    def test_free_runtime(self):
        with patch.dict(os.environ, DATAAPI_TOKEN="ignored"), patch(
            "update.sync", side_effect=AssertionError
        ), patch.object(lite, "sync", return_value=True) as free:
            self.assertTrue(refresh("20261229", False))
            free.assert_called_once_with("20261229", False)
            self.assertTrue(limited())
        frame = pd.DataFrame([dict(dt="20261229", prev="20261228")])
        with patch.object(lite, "prepare", return_value=frame):
            prepare_day("20261229", "20261228")
            self.assertTrue(prepared("20261229"))
            with self.assertRaises(ValueError):
                prepare_day("20261229", "20261225")
            self.assertFalse(prepared("20261229"))

    def test_android_alerts(self):
        url = "/api/android-alerts"
        self.assertEqual(self.client.get(url).status_code, 401)
        with patch("state.time.time", return_value=time.time()-121):
            alert("old", "expired")
        alert("first", "one")
        alert("second", "two")
        rows = self.client.get(url, headers=self.auth).json["events"]
        self.assertEqual([row[2] for row in rows], ["one", "two"])

    def test_app_pair(self):
        issue = lambda: self.client.post("/api/app-pair", json={}, headers=self.auth).json["code"]
        use = lambda code: self.client.post("/pair", json={"code": code})
        self.assertEqual(self.client.post("/api/app-pair", json={}).status_code, 401)
        old, current = issue(), issue()
        self.assertEqual(use(old).status_code, 401)
        self.assertEqual(use(current).json["key"], os.environ["DRAGON_KEY"])
        self.assertEqual(use(current).status_code, 401)
        expired = issue()
        with patch("api.time.time", return_value=time.time()+301):
            self.assertEqual(use(expired).status_code, 401)

    def test_pending_login_is_stable(self):
        import pair

        pending = {
            "BackendState": "NeedsLogin",
            "AuthURL": "https://example.invalid/pending",
        }
        with patch.object(pair, "root") as folder, patch.object(
            pair, "status", return_value=pending
        ), patch.object(pair.subprocess, "run") as run:
            folder.__truediv__.return_value.exists.return_value = True
            for _ in range(2):
                self.assertEqual(pair.link(), pending["AuthURL"])
            run.assert_not_called()

    def test_private_pair(self):
        import hashlib
        import time

        code = "z" * 43
        k = "pair-" + hashlib.sha256(code.encode()).hexdigest()
        put(k, int(time.time()) - 1)

        def request():
            return self.client.post("/pair", json={"code": code})

        self.assertEqual(request().status_code, 401)
        put(k, int(time.time()) + 300)
        self.assertEqual(request().get_json()["key"], "x" * 48)
        self.assertEqual(request().status_code, 401)

    def test_rankings(self):
        dt = "20261229"
        codes = [str(i) for i in range(2500)]
        p = pd.DataFrame(
            dict(
                ts_code=codes,
                dt=dt,
                prev="20261228",
                avg20=1e8,
                streak=1,
                boards=2,
                chg5=0.05,
            )
        )
        q = pd.DataFrame(
            dict(
                ts_code=codes,
                name="demo",
                open=10.2,
                price=10.6,
                high=10.7,
                prev_close=10,
                limit_up=11,
                amount_yuan=range(1, 2501),
                amount_wan=1,
                quote_time=dt + "092506",
            )
        )
        a = pd.DataFrame(
            dict(
                ts_code=codes,
                dt=dt,
                bins=30,
                tail_bins=3,
                final_time=92506000,
                opening=10.2,
                v24=range(1, 2501),
                rush=0.01,
                lift=0.03,
                expansion=0.3,
                imbalance=0.1,
                fade=0.2,
            )
        )
        stamp = datetime(2026, 12, 29, 9, 25, 9)
        snap = ranking.build(p, q, stamp, a)
        self.assertEqual(snap["rows"][0]["ts_code"], "2499")
        self.assertEqual(
            snap, ranking.build(p, q.assign(price=1, high=100, amount_yuan=0), stamp, a)
        )
        with self.assertRaises(ValueError):
            ranking.build(p, q, stamp, a.assign(bins=1))
        with self.assertRaises(ValueError):
            ranking.build(p, q, stamp.replace(hour=10))
        with self.assertRaises(ValueError):
            ranking.build(p, q.assign(quote_time=dt + "092511"), stamp, a)
        q["quote_time"] = dt + "100005"
        live = ranking.build(p, q, stamp.replace(hour=10, minute=0))
        self.assertEqual(live["slot"], "live")
        self.assertEqual(len(live["rows"]), 30)
        self.assertAlmostEqual(live["rows"][0]["gain"], 0.06)

    def test_free_capture_first_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prior = root / "free.parquet"
            pd.DataFrame({"ts_code": ["600000.SH"]}).to_parquet(prior)
            for minute in (35, 40):
                with patch.object(forward, "ROOT", root), patch.object(
                    forward, "datetime"
                ) as clock, patch.object(
                    forward, "morning", return_value=(pd.DataFrame(), "retail_proxy")
                ), patch.object(
                    quotes, "fetch_quotes", return_value={"rows": []}
                ), patch.object(
                    forward.monitor, "fresh", return_value=pd.DataFrame({"px": [10.0]})
                ), patch.object(
                    forward,
                    "score",
                    return_value=(
                        pd.DataFrame({"rank": [1]}),
                        pd.DataFrame({"coverage": [1.0]}),
                    ),
                ):
                    clock.now.return_value = datetime(
                        2026, 12, 29, 9, minute, 5, tzinfo=CN
                    )
                    _, mood = forward.capture(root, prior_file=prior)
                    self.assertTrue(mood.free.iloc[0])
                    files = (root / "forward" / "20261229").glob(
                        f"09{minute}*_*.parquet"
                    )
                    self.assertEqual(len(list(files)), 3)

    def test_workspace(self):
        second = api.app.test_client()

        def call(client, **kwargs):
            return client.post("/api/desk", json=kwargs, headers=self.auth).get_json()

        self.assertEqual(
            second.post("/api/desk", json={"cmd": "profile"}).status_code, 401
        )
        self.assertEqual(second.get("/desk/terminal.py").status_code, 404)
        self.assertIn("error", call(second, cmd="rebuild"))
        call(self.client, cmd="profile", key="favs", code="600000.SH", add=True)
        call(second, cmd="profile", key="favs", code="000001.SZ", add=True)
        call(second, cmd="profile", key="memo:20261229:600000.SH", value="note")
        a = call(self.client, cmd="profile")["data"]
        self.assertEqual(a["favs"], ["600000.SH", "000001.SZ"])
        self.assertEqual(a["memo:20261229:600000.SH"], "note")
        self.assertIn(
            "error", call(second, cmd="profile", key="worker", value="override")
        )
        put(
            "0935",
            dict(
                date=day(),
                rows=[dict(rank=1, ts_code="600000.SH")],
                mood={},
                complete=False,
            ),
        )
        state2 = second.get("/api/state", headers=self.auth).get_json()
        snap = call(self.client, cmd="pulse_forward", dt=day())["data"]
        self.assertEqual(snap[0]["rows"], state2["0935"]["rows"])

    def test_access(self):
        self.assertEqual(self.client.get("/api/state").status_code, 401)
        self.assertEqual(
            self.client.get("/api/state", headers=self.auth).status_code, 200
        )
        self.assertEqual(self.client.get("/push.pem").status_code, 404)
        self.assertEqual(
            self.client.post(
                "/api/push",
                json={"endpoint": "https://localhost/foo"},
                headers=self.auth,
            ).status_code,
            400,
        )
        for path in ["/", "/app.js", "/sw.js", "/app.webmanifest", "/icon512.png"]:
            with self.client.get(path) as r:
                self.assertEqual(r.status_code, 200)

    def test_rule_validation(self):
        data = {"code": "600000.SH", "stop": 9, "take": 10}
        for x, code in [
            ([data], 200),
            ([data, data], 400),
            ([dict(data, take=8)], 400),
            ([dict(data, stop="9")], 400),
            ([], 200),
        ]:
            self.assertEqual(
                self.client.post("/api/rules", json=x, headers=self.auth).status_code,
                code,
            )

    def test_cross(self):
        dt = datetime(2026, 12, 25, 10, 0, 0, tzinfo=CN)
        rules = [dict(code="600000.SH", buy=9, stop=7, take=11)]

        def check(t, p):
            return check_rules(
                rules,
                [dict(ts_code="600000.SH", quote_time="20261225" + t, price=p)],
                dt,
            )

        self.assertFalse(check("095939", 6))
        self.assertFalse(check("100001", 6))
        for p in (8, 8, 7, 12, 12):
            check("095959", p)
        self.assertEqual(
            len(self.client.get("/api/state", headers=self.auth).json["events"]), 3
        )

    def test_delivery(self):
        alert("id", "test")
        put("subscription", {"endpoint": "example"})
        fail = Mock(side_effect=RuntimeError)
        with patch.dict(os.environ, {"PUSH_CONTACT": "mailto:test@example.com"}):
            push.deliver(fail)
            with state.db() as c:
                self.assertEqual(
                    c.execute("select status,attempts from alerts").fetchone(),
                    ("queued", 1),
                )
                c.execute("update alerts set retry=0")
            push.deliver(Mock())
            with state.db() as c:
                self.assertEqual(
                    c.execute("select status from alerts").fetchone()[0], "sent"
                )

    def test_expire(self):
        alert("id", "test")
        with state.db() as c:
            c.execute("update alerts set stamp=0")
        self.assertFalse(push.deliver(Mock()))

    def test_signal_gate(self):
        x = pd.DataFrame(
            [
                dict(
                    ts_code=str(i),
                    quality=i != 0,
                    quote_ok=i != 1,
                    warnings="",
                    est_net=0.1,
                    rank=i + 1,
                )
                for i in range(4)
            ]
        )
        self.assertEqual(observe(x), ["2"])

    def test_free_gate(self):
        mood = pd.DataFrame([dict(auction_source="retail_proxy", coverage=1.0)])
        rows = pd.DataFrame([dict(ts_code="600000.SH", rank=1)])
        with patch("runner.FREE", True), patch("runner.observe") as gate, patch.object(
            service, "view", return_value={"rows": [{}]}
        ):
            publish("20261229", "0935", rows, mood, lite.MODELS, True)
            gate.assert_not_called()
            self.assertFalse(get("0935")["complete"])
            self.assertEqual(get("0935")["ideas"], [])

    def test_free_calendar(self):
        days = pd.DataFrame(
            [dict(cal_date="20261229", pretrade_date="20261228", is_open=1)]
        )
        with patch.object(lite, "sessions", return_value=days):
            self.assertEqual(lite.previous("20261229"), ("20261228", True))
            with self.assertRaises(ValueError):
                lite.previous("20261230")

    def test_pages(self):
        data = dict(
            fields=["ts_code", "trade_date"], items=[["x", "20261225"]], has_more=True
        )
        c = Mock()
        c.call_api.side_effect = [data, data]
        with self.assertRaises(ValueError):
            update.fetch(c, "stock_st")

    def test_expired_token(self):
        c = Mock()
        c.call_api.side_effect = RuntimeError("40101 secret")
        self.assertFalse(update.sync("20261228", client=c))
        self.assertEqual(get("sync")["status"], "令牌过期")
        self.assertNotIn("secret", str(get("sync")))

    def test_auction(self):
        dt = "20261225"
        self.assertEqual(len(rec.build_schedule(dt)), 58)
        with patch.object(lite, "universe", return_value=["600000.SH"]), patch("runner.now", return_value=datetime(2026, 12, 25, 10, tzinfo=CN)):
            self.assertFalse(auction(dt)["complete"])

    def test_all_rounds(self):
        dt = "20261225"

        def record(universe, day, label, args, executor):
            folder = rec.SNAP_DIR / day
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.strptime(day + label, "%Y%m%d%H%M%S")
            pd.DataFrame(
                [
                    dict(
                        ts_code="600000.SH",
                        name="demo",
                        source="tencent",
                        bid1=10.0,
                        bid1_vol=4,
                        bid2_vol=1,
                        ask1_vol=4,
                        ask2_vol=0,
                        open=10.0,
                        prev_close=9.0,
                        quote_time=day + label,
                        fetched_at=stamp.isoformat(),
                    )
                ]
            ).to_parquet(folder / (label + ".parquet"))
            return dict(missing=0, stale_date=0)

        with patch.object(lite, "universe", return_value=["600000.SH"]), patch(
            "runner.now", return_value=datetime(2026, 12, 25, 9, 14, tzinfo=CN)
        ), patch(
            "runner.time.sleep"
        ), patch.object(
            rec, "run_round", record
        ):
            report = auction(dt)
            self.assertTrue(report["complete"])
            self.assertEqual(len(report["rounds"]), 58)
            self.assertEqual(report["leaders"][0]["matched"], 400)
            with forward.connect(2) as c:
                x, source = forward.morning(c, dt)
                self.assertEqual(source, "retail_proxy")
                self.assertEqual(x.opening.iloc[0], 10)

    def test_missing_calendar(self):
        with self.assertRaises(ValueError):
            update.previous(pd.DataFrame(columns=["exchange", "cal_date"]), "20261225")


if __name__ == "__main__":
    unittest.main()
