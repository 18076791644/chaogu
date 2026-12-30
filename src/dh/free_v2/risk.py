import pandas as pd, numpy as np, duckdb


def asof(cal, h, indices, deals, sales):
    days = cal.dt.tolist()
    last = days[-1]
    assert max(h.dt) <= last
    codes = (
        h[["ts_code"]]
        .drop_duplicates()
        .assign(SECURITY_CODE=lambda x: x.ts_code.str[:6])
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
            cal=cal, h=h, indices=indices, deals=deals, sales=sales
        ).items():
            c.register(k, frame)
        return c.execute(
            """with dates as (select dt, row_number() over(order by dt) i,strptime(dt,'%Y%m%d') stamp from cal),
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
 select ts_code,prev,coalesce(discount,false) discount,coalesce(reduced,false) reduced,coalesce(alert,false) abnormal
 from block_agg full join reduce_agg using(ts_code,prev) full join alerts using(ts_code,prev)"""
        ).df()
