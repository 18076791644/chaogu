"""Past daily state, quote-only predictors and separate forward outcomes."""

from .source import db, raw
from pathlib import Path
import sys


def state(c, out):
    for k in ("raw", "cal", "snap", "bars"):
        c.read_parquet(str(out / (k + ".parquet"))).create_view(k)
    build_state(c)


def build_state(c):
    c.execute(
        """create temp table h as with a as (
 select *,close=up_limit sealed,exp(sum(ln(close/pre_close)) over w) norm,row_number() over w age,
 sum((close<>up_limit)::int) over w grp from raw window w as(partition by ts_code order by dt))
 select *,norm/close adj,case when sealed then row_number() over(partition by ts_code,grp order by dt)-1 else 0 end height,
 norm/lag(norm,5) over w-1 change5,norm/lag(norm,10) over w-1 change10,norm/lag(norm,20) over w-1 ret20,
 units/nullif(avg(units) over(w rows between 5 preceding and 1 preceding),0) vol_ratio_5d,
 sum(sealed::int) over(w rows between 60 preceding and 1 preceding) cnt_u_60d,
 avg(norm) over(w rows between 4 preceding and current row) ma5,
 avg(norm) over(w rows between 9 preceding and current row) ma10,avg(norm) over v ma20,
 avg(norm) over(w rows between 59 preceding and current row) ma60,
 max(norm*high/close) over v resistance,min(norm*low/close) over v floor20,
 norm>avg(norm) over v+2*stddev_pop(norm) over v breakout_prev,
 (close/pre_close-1)*100 pct_chg,100*(open/pre_close-1) gap_open_pct,
 (low=up_limit)::int is_yizi,lag(sealed) over w prev_board
 from a window w as(partition by ts_code order by dt),v as(w rows between 19 preceding and current row)"""
    )
    c.execute(
        """create temp table observations as select s.*,cal.prev,cal.nxt,
 s.vol35/avg(s.vol35) over w vr,s.cash35/avg(s.cash35) over w surge,
 d.pre_close,d.open,d.up_limit,d.down_limit,d.is_st,
 px35/d.pre_close-1 gain,d.open/d.pre_close-1 gap,px35*vol35/cash35-1 strength,
 (hi35-lo35)/d.pre_close amplitude,px35/d.open-1 from_open_px,
 h.sector,h.close,h.sealed,h.height,h.vol_ratio_5d,h.ret20,h.cnt_u_60d,h.is_yizi,h.pct_chg,h.amount,h.gap_open_pct,
 h.turnover_ratio,h.float_mv,h.change5,h.change10,h.breakout_prev,h.age,h.is_st prior_st,
 h.ma5>h.ma10 and h.ma10>h.ma20 and h.norm>h.ma5 trend,
 h.ma10/h.norm*d.pre_close ma10,h.ma20/h.norm*d.pre_close ma20,h.resistance/h.norm*d.pre_close resistance,
 h.floor20/h.resistance tight,h.open/h.pre_close-1 day_gap,(h.high-h.low)/h.pre_close range_pct,
 (h.close-h.low)/nullif(h.high-h.low,0) close_loc,h.close/p.earlier-1 late_return
 from snap s join cal using(dt) join raw d using(ts_code,dt)
 join h on h.ts_code=s.ts_code and h.dt=cal.prev left join (select ts_code,dt,px35 as earlier from snap) p on p.ts_code=s.ts_code and p.dt=cal.prev
 where n35=5 and cash35>0 and vol35>0 and d.open>0
 window w as(partition by s.ts_code order by s.dt rows between 5 preceding and 1 preceding)"""
    )


def prepare_panels(out, neutral=False):
    with db() as c:
        state(c, out)
        if neutral:
            c.execute("update observations set sector=\x27market\x27")
        for name, q in QUERIES.items():
            if neutral:
                continue
            c.execute(
                f"copy ({q} order by dt,ts_code) to ? (format parquet,compression zstd)",
                [str(out / (name + ".parquet"))],
            )
            print(name, flush=True)
        force(c)
        if neutral:
            out = out / "neutral_data"
            out.mkdir(exist_ok=True)
        for t in [35, 45, 60]:
            c.execute(
                f"""copy ({break_sql(t)}) to ? (format parquet,compression zstd)""",
                [str(out / f"b{t}.parquet")],
            )
            print(t, flush=True)
        costs(c, out)


def costs(c, out):
    c.read_parquet(str(out / "b*.parquet").replace("b*", "b[346][050]")).create_view(
        "br"
    )
    c.execute(
        """copy (with buys as (select b.ts_code,b.dt,b.decision,arg_min(least(least(round(up_limit*100)-1,floor(price*101+1e-7)),ceil(amount/vol*100.1-1e-8)),minute_no)/100 cost
 from br b join bars using(ts_code,dt) where minute_no between decision+1 and decision+5 and round(high*100)<=least(round(up_limit*100)-1,floor(price*101+1e-7))
 and vol>=20000 and amount/vol between low-.005 and high+.005 group by 1,2,3),
 sells as (select m.ts_code,m.dt,arg_min(greatest(round(d.down_limit*100)+1,floor(m.amount/m.vol*99.9+1e-8)),minute_no)/100*d.adj proceeds
 from bars m join h d using(ts_code,dt) where minute_no<=35 and m.vol>=20000 and round(m.low*100)>round(d.down_limit*100)
 and m.amount/m.vol between m.low-.005 and m.high+.005 group by 1,2,d.adj)
 select b.ts_code,b.dt,b.decision,b.nxt known,(cost is not null)::int filled,proceeds/(cost*d.adj)-1-.002 net
 from br b join h d using(ts_code,dt) left join buys using(ts_code,dt,decision) left join sells s on s.ts_code=b.ts_code and s.dt=b.nxt)
 to ? (format parquet)""",
        [str(out / "targets.parquet")],
    )


QUERIES = {
    "history": "select ts_code,dt,close,pre_close,adj,up_limit,down_limit,sealed,height,is_st,norm<ma5 below,pct_chg,sector,prev_board,float_mv from h",
    "boards": """select o.*,d.adj,d.close final_px,d.high day_high,d.sealed seal,
  e.open/e.pre_close-1 premium,e.adj next_adj,e.down_limit next_down,
  n.cash35/n.vol35 next_vwap,n.hi35 next_hi,n.lo35 next_lo,n.n35 next_n
  from observations o join h d using(ts_code,dt) left join h e on e.ts_code=o.ts_code and e.dt=o.nxt
  left join snap n on n.ts_code=o.ts_code and n.dt=o.nxt
  where o.sealed and not prior_st and not o.is_st""",
    "morning": """select ts_code,dt,prev,sector,gain,gap,px35 px,cash35 cash5,float_mv circ_mv,change5,change10,
  sealed,trend,ma10,ma20,pct_chg from observations where not is_st and age>=120 and up_limit/pre_close between 1.09 and 1.11""",
}


def force(c):
    c.execute(
        """create temp table force as with r as (select *,amount*coalesce((2*close-high-low)/nullif(high-low,0),0) pressure
   from bars where minute_no<=60)
   select ts_code,dt,t,sum(pressure) force_now,sum(pressure) filter(minute_no>t-5) force5,
   sum(amount) filter(minute_no>t-5) amt5 from r join (values (35),(45),(60)) v(t) on minute_no<=t group by 1,2,3"""
    )


def break_sql(t):
    return f"""with s as (select ts_code,dt,prev,nxt,sector,{t} decision,pre_close,up_limit,
   sealed,hi{t} peak,px{t} price,pct_chg yesterday,gap,float_mv circ_mv,breakout_prev,vr,surge,gain opening_gain,
   px{t}/pre_close-1 g,px{t}*vol{t}/cash{t}-1 distance,px{t}/hi{t}-1 retreat,
   (hi{t}-lo{t})/pre_close spread,cash{t} cash_now,force_now/cash{t} pressure,
   force5/nullif(amt5,0) recent,amt5/cash{t} burst,cash{t}/float_mv turn,abs(g)*1e7/cash{t} illiq,
   px{t}/resistance-1 edge,change5 chg,g-gap advance,tight,g-gain slope
   from observations join force using(ts_code,dt) where t={t} and n{t}={t-30} and cash{t}>0 and vol{t}>0
   and not is_st and age>=120 and up_limit/pre_close between 1.09 and 1.11),
   r as (select *,avg(g) over w industry,avg(pressure) over w industry_flow,avg((g>.02)::int) over w strong,
   cash_now/avg(cash_now) over(partition by ts_code order by dt rows between 5 preceding and 1 preceding) abnormal
   from s window w as(partition by dt,sector))
   select *,g gain,g-industry relative from r where not sealed and peak<up_limit-.005 and g between .0099999 and .0500001 and cash_now>=5000000 and distance>0 and g>industry and edge>=-.02 and price<=98
   order by dt,ts_code"""


if __name__ == "__main__":
    prepare_panels(Path(sys.argv[1]))
