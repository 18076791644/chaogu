"""Point-in-time main board panel. All daily inputs stop at the prior trading day."""

from datetime import datetime, timedelta
import pandas as pd
from dh.data.duck import src, connect
from dh.research import early_models
from .auction import ROOT
from dh.live.monitor import date_key


def prior(c, start, end):
    low = (datetime.strptime(date_key(start), "%Y%m%d") - timedelta(days=85)).strftime(
        "%Y%m%d"
    )
    date_key(end)
    c.execute(
        f"""create or replace temp table sessions as select cal_date dt,pretrade_date prev
    from {src('trade_cal')} where exchange='SSE' and is_open=1 and cal_date between '{start}' and '{end}'"""
    )
    c.execute(
        f"""create or replace temp table hist as
    with h as (select d.ts_code,d.trade_date,d.pct_chg pct,d.amount*1000 turnover,
      d.close*a.adj_factor adjpx,coalesce(l.n,0) streak,
      avg(turnover) over w avg20,sum((streak>0)::int) over w boards,
      max(streak) over w height,adjpx/lag(adjpx,5) over w-1 chg5,
      adjpx/lag(adjpx,15) over w-1 chg15,count(*) over w observations
      from {src('daily')} d join {src('adj_factor')} a using(ts_code,trade_date)
      left join (select ts_code,trade_date,max(limit_times) n from {src("limit_list_d")} where "limit"='U' group by 1,2) l using(ts_code,trade_date)
      where d.trade_date between '{low}' and '{end}' and (d.ts_code like '00%.SZ' or d.ts_code like '60%.SH')
      window w as (partition by d.ts_code order by d.trade_date rows between 19 preceding and current row))
    select s.*,h.* exclude(trade_date,adjpx,observations),f.net_amount_rate flow,coalesce(hot.heat,0) heat,themes.theme
    from h join sessions s on s.prev=h.trade_date
    left join {src("moneyflow_dc")} f on h.ts_code=f.ts_code and f.trade_date=s.prev
    left join (select ts_code,trade_date,max(1.0/rank) heat from {src('ths_hot')}
    where replace(left(rank_time,10),'-','')=trade_date and rank>0 group by 1,2) hot on hot.ts_code=h.ts_code and hot.trade_date=s.prev
    left join (select trade_date,con_code,arg_max(name,hot_num order by ts_code) theme
        from {src('kpl_concept_cons')} where trade_date between '{low}' and '{end}' group by 1,2) themes
        on themes.con_code=h.ts_code and themes.trade_date=s.prev
    where observations=20 and avg20>0 and not exists(select 1 from {src('stock_st')} st where st.ts_code=h.ts_code and st.trade_date=s.prev)"""
    )
    if c.execute("select count(*)-count(distinct (dt,ts_code)) from hist").fetchall()[
        0
    ][0]:
        raise ValueError("Duplicate prior records")


def historic(c, start, end, minute):
    c.read_parquet(str(early_models.RAW)).create_view("minutes", replace=True)
    c.read_parquet(str(ROOT / "auction/*.parquet")).create_view(
        "auctions", replace=True
    )
    return c.execute(
        f"""with q as (select dt,ts_code,arg_max(close,minute_no) px,sum(amount) cash
    from minutes where minute_no between 31 and {minute} and dt between '{start}' and '{end}'
    group by 1,2 having count(distinct minute_no)={minute-30} and count(*)={minute-30})
    select h.*,q.px,q.cash,d.open,d.pre_close,l.up_limit,a.* exclude(dt,ts_code)
    from hist h join q using(dt,ts_code)
    join {src('daily')} d on d.ts_code=h.ts_code and d.trade_date=h.dt
    join {src('stk_limit')} l on l.ts_code=h.ts_code and l.trade_date=h.dt
    left join auctions a on a.ts_code=h.ts_code and a.dt=h.dt
    where d.open>0 and d.pre_close>0 and q.px>0"""
    ).df()


def labels(c):
    # Isolated post-session labels. Three trading days required even for shorter targets.
    return c.execute(
        f"""with t as (select dt,lead(dt) over w d1,lead(dt,2) over w d2,lead(dt,3) over w maturity
      from sessions window w as(order by dt)),
    u as (select ts_code,trade_date,max(limit_times) n from {src("limit_list_d")} where "limit"='U' group by 1,2),
    p as (select ts_code,trade_date,open*adj_factor op,adj_factor adj from {src("daily")} d join {src('adj_factor')} a using(ts_code,trade_date) where trade_date>=(select min(dt) from sessions))
    select h.dt,h.ts_code,t.maturity,coalesce(a.n,0) board,cast(fail.ts_code is not null as int) broken,
    coalesce(b.n,0) next_board,coalesce(z.n,0) third_board,p3.op/p0.adj exit_px,p1.op/p0.adj next_px
    from hist h join t using(dt)
    left join (select distinct ts_code,trade_date from {src("limit_list_d")} where "limit"='Z') fail on fail.ts_code=h.ts_code and fail.trade_date=t.dt
    left join u a on a.ts_code=h.ts_code and a.trade_date=t.dt
    left join u b on b.ts_code=h.ts_code and b.trade_date=t.d1
    left join u z on z.ts_code=h.ts_code and z.trade_date=t.d2
    left join p p0 on p0.ts_code=h.ts_code and p0.trade_date=t.dt
    left join p p1 on p1.ts_code=h.ts_code and p1.trade_date=t.d1
    left join p p3 on p3.ts_code=h.ts_code and p3.trade_date=t.maturity"""
    ).df()


def fill_labels(c, x, minute):
    # Five full bars, same 1% chase ceiling and 0.5% participation as minute_fills.
    c.register("shortlist", x[["dt", "ts_code", "px", "up_limit"]])
    return c.execute(
        f"""select s.dt,s.ts_code,
        max(case when high>0 and low>0 and vol>=20000 and amount>0
        and amount/vol between low-.005 and high+.005
        and round(high*100)<=least(round(s.up_limit*100)-1,floor(s.px*101+.0000001))
        then 1 else 0 end) fill_lot
        from shortlist s left join minutes b on s.dt=b.dt and s.ts_code=b.ts_code
        and b.minute_no between {minute+1} and {minute+5}
        group by 1,2"""
    ).df()
