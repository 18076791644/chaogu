"""Prior-day event features. Never use the date of the end of a disposal as publication."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import duckdb
from .audit import reconcile

FLOW = ["board_net_rate", "inst_net"]
MASK = ["discount", "reduced", "abnormal"]


def local_boards(out):
    check = reconcile(out)
    if check[check.kind == "inst"].errors.sum():
        raise ValueError("seat gate failed")
    board = pd.read_parquet(
        out / "em/board/2024-07-01_2026-12-25/rows.parquet",
        columns=[
            "SECUCODE",
            "TRADE_DATE",
            "EXPLANATION",
            "BILLBOARD_NET_AMT",
            "ACCUM_AMOUNT",
        ],
    )
    board = board.rename(
        columns={
            "SECUCODE": "ts_code",
            "EXPLANATION": "reason",
            "BILLBOARD_NET_AMT": "net_amount",
            "ACCUM_AMOUNT": "amount",
        }
    )
    board["trade_date"] = board.TRADE_DATE.str[:10].str.replace("-", "")
    seats = duckdb.sql(
        """select ts_code,trade_date,reason,side,exalter,buy,sell,net_buy from 'E:/tigerboard_data/clean/top_inst.parquet' where trade_date between '20240701' and '20261225'"""
    ).df()
    if set(board.trade_date) != set(seats.trade_date):
        raise ValueError("seat coverage")
    return board[["ts_code", "trade_date", "reason", "net_amount", "amount"]], seats


def archive(out, kind):
    return pd.read_parquet(out / "em" / kind / "2025-06-01_2026-12-25" / "rows.parquet")


def asof(cal, h, indices, board, seats, deals, sales):
    # Restrict all event tables to the requested as-of interval before constructing features.
    days = cal.dt.tolist()
    last = days[-1]
    assert max(h.dt) <= last
    codes = (
        h[["ts_code"]]
        .drop_duplicates()
        .assign(SECURITY_CODE=lambda x: x.ts_code.str[:6])
    )
    board = board[board.trade_date <= last].copy()
    seats = seats[seats.trade_date <= last].copy()
    board["shock"] = board.reason.str.contains("严重异常波动|严重异动", na=False)
    board = (
        board.sort_values(["amount", "reason"], ascending=[False, True])
        .assign(
            anyshock=lambda a: a.groupby(["trade_date", "ts_code"]).shock.transform(
                "max"
            )
        )
        .drop_duplicates(["trade_date", "ts_code"])
    )
    board["ratio"] = board.net_amount / board.amount.replace(0, np.nan)
    seats = seats[seats.exalter.str.contains("机构专用", na=False)].copy()
    # Repeated copies on both lists are counted with maximum side multiplicity.
    seats["occ"] = seats.groupby(
        ["trade_date", "ts_code", "side", "reason", "buy", "sell"], dropna=False
    ).cumcount()
    seats = seats.drop_duplicates(
        ["trade_date", "ts_code", "reason", "buy", "sell", "occ"]
    )
    seats = seats.merge(
        board[["trade_date", "ts_code", "reason"]],
        on=["trade_date", "ts_code", "reason"],
    )
    deals = deals[
        ["SECURITY_CODE", "TRADE_DATE", "PREMIUM_RATIO", "DEAL_PRICE", "CLOSE_PRICE"]
    ].merge(codes, on="SECURITY_CODE")
    deals["when_known"] = pd.to_datetime(deals.TRADE_DATE)
    deals = deals[deals.when_known <= pd.Timestamp(last)]
    if not np.allclose(
        deals.DEAL_PRICE / deals.CLOSE_PRICE - 1, deals.PREMIUM_RATIO, atol=1e-9, rtol=0
    ):
        raise ValueError("premium units")
    sales = sales[["SECURITY_CODE", "NOTICE_DATE", "EITIME", "DIRECTION"]].merge(
        codes, on="SECURITY_CODE"
    )
    sales["notice"] = pd.to_datetime(sales.NOTICE_DATE)
    sales["published"] = pd.to_datetime(sales.EITIME).dt.normalize()
    sales = sales[
        (sales.DIRECTION == "减持")
        & sales.published.le(pd.Timestamp(last))
        & sales.notice.le(pd.Timestamp(last))
    ]
    with duckdb.connect() as c:
        c.execute("set threads=4;set memory_limit='5GB'")
        for k, frame in dict(
            cal=cal, h=h, indices=indices, bb=board, ss=seats, deals=deals, sales=sales
        ).items():
            c.register(k, frame)
        return c.execute(
            """with dates as (select dt, row_number() over(order by dt) i,strptime(dt,'%Y%m%d') stamp from cal),
  board_agg as (select bb.ts_code,p.dt prev,avg(ratio) filter(where p.i<=d.i+4) board_net_rate,bool_or(anyshock) reason_hit
    from bb join dates d on d.dt=bb.trade_date join dates p on p.i between d.i and d.i+9 group by 1,2),
  seat_agg as (select ss.ts_code,p.dt prev,sum(net_buy) inst_net
    from ss join dates d on d.dt=ss.trade_date join dates p on p.i between d.i and d.i+4 group by 1,2),
  block_agg as (select ts_code,dt prev,min(PREMIUM_RATIO)<-.05 discount from deals join dates
     on when_known between stamp-interval 10 day and stamp group by 1,2),
  reduce_agg as (select ts_code,dt prev,true reduced from sales join dates
    on notice between stamp-interval 20 day and stamp and published<=stamp group by 1,2),
  prices as (select h.ts_code,h.dt prev,h.close*adj px,m.close idx,d.i,up_limit/pre_close between 1.09 and 1.11 valid
   from h join indices m on m.dt=h.dt and right(h.ts_code,2)=m.market join dates d on d.dt=h.dt),
  deviation as (select ts_code,prev,
   (i-lag(i,10) over w=10 and min(valid::int) over(w rows between 9 preceding and current row)=1 and px/lag(px,10) over w-idx/lag(idx,10) over w>=1) or
   (i-lag(i,30) over w=30 and min(valid::int) over(w rows between 29 preceding and current row)=1 and px/lag(px,30) over w-idx/lag(idx,30) over w>=2) shock
   from prices window w as(partition by ts_code order by prev)),
  alerts as (select ts_code,p.dt prev,true alert from deviation join dates d on prev=d.dt join dates p on p.i between d.i and d.i+9 where shock group by 1,2)
  select ts_code,prev,board_net_rate,inst_net,coalesce(discount,false) discount,coalesce(reduced,false) reduced,
  coalesce(alert,false) or coalesce(reason_hit,false) abnormal
  from board_agg full join seat_agg using(ts_code,prev) full join block_agg using(ts_code,prev)
  full join reduce_agg using(ts_code,prev) full join alerts using(ts_code,prev)"""
        ).df()


def index_data(out):
    import requests, json

    x = duckdb.sql(
        """select trade_date dt,right(ts_code,2) market,close from 'E:/tigerboard_data/clean/index_daily.parquet'
 where ts_code in ('000001.SH','399001.SZ') and trade_date between '20240101' and '20261225'"""
    ).df()

    for code in ("sh000001", "sz399001"):
        market = code[:2].upper()
        path = out / (code + ".json")
        if not path.exists():
            r = requests.get(
                "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
                params={"param": code + ",day,2026-12-21,2026-12-25,20,qfq"},
                timeout=15,
            )
            rows = r.json()["data"][code]["day"]
            path.write_text(json.dumps(rows))
        for row in json.loads(path.read_text()):
            day = row[0].replace("-", "")
            prior = x[(x.dt == day) & (x.market == market)]
            if len(prior):
                assert abs(prior.close.item() - float(row[2])) < 0.00501
            elif day in ("20261223", "20261224"):
                x.loc[len(x)] = [day, market, float(row[2])]
    return x


def prepare(out):
    cal = pd.read_parquet(out / "base/cal.parquet")
    h = pd.read_parquet(out / "base/history.parquet")
    dates = index_data(out)
    for market in ["SH", "SZ"]:
        missing = set(cal.dt) - set(dates[dates.market == market].dt)
        print(market, "missing", sorted(missing))
        assert not missing
    x = asof(
        cal, h, dates, *local_boards(out), archive(out, "block"), archive(out, "reduce")
    )
    assert not x.duplicated(["ts_code", "prev"]).any()
    print(x[MASK].sum())
    x.to_parquet(out / "events.parquet", index=False)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
