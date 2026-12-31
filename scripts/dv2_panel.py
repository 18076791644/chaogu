"""Point-in-time V2 features, read-only frozen V1 raw partitions."""

from dv2_raw import ROOT, conn
from dragon_data import TRAIN, LOCK, TEST, END
from dragon_panel import stages, view, STATE, summarize
import sys


def build(test):
    if test:
        from dv2_run import verify

        verify()
    lo, hi = (TEST, END) if test else (TRAIN, LOCK)
    dest = ROOT / ("test" if test else "dev")
    with conn() as c:
        view(c, stages(test))
        p = summarize(c, hi)
        c.register("path", p)
        c.read_parquet(str(STATE / "raw.parquet")).create_view("sw")
        c.read_parquet(
            [
                str(f)
                for s in (["dev", "test"] if test else ["dev"])
                for f in (ROOT / s).glob("first*.parquet")
            ]
        ).create_view("raw30")
        c.execute(
            """create temp table firstbar as
          with a as (select ts_code,dt,max(vol) v30,max(amount) a30 from raw30 group by 1,2 having count(*)=1)
          select a.*,case when count(*) over w=5 and min(i) over w=i-5 then avg(v30) over w end base5
          from a join cal using(dt) window w as (partition by ts_code order by dt rows between 5 preceding and 1 preceding)"""
        )
        c.execute(
            """create temp table gaps as with u as (
          select a.ts_code,a.dt,a.prev,a.pre_close,a.open,a.up_limit,a.open/a.pre_close-1 gap,
            b.sealed,b.height,b.oneprice,b.cash prev_cash,z.sector
          from d a join d b on a.ts_code=b.ts_code and a.prev=b.dt
          left join sw z on z.ts_code=b.ts_code and z.dt=b.dt
          where not a.is_st and a.open>0)
          select *,case when sector is null then 0 else avg(gap) over(partition by dt,sector)-avg(gap) over(partition by dt) end auc_link,
            avg(gap) filter(sealed) over(partition by dt) premium,
            avg(gap) filter(height>=2) over(partition by dt) multi
          from u"""
        )
        c.execute(
            """create temp table main as with hist as (
            select dt prev,countif(sealed) n,countif(sealed)/nullif(countif(touched),0) seal,
            countif(height>=2) promoted,max(height) space,
            countif(close>pre_close)/nullif(countif(close<>pre_close),0) breadth
            from d where not is_st group by dt),
          y as (select *,promoted/nullif(lag(n) over(order by prev),0) advance_rate from hist)
          select g.*,y.seal,y.space,y.breadth,y.advance_rate,1-p.first_touch/330 early,p.reopen,p.locked_share,
             f.v30,f.a30,ln(1+f.v30/nullif(f.base5,0)) log_ratio30,f.a30/g.prev_cash share30
          from gaps g join path p using(ts_code,prev) join y using(prev)
          left join firstbar f using(ts_code,dt)
          where height=1 and not oneprice and first_touch<=60 and g.prev_cash>0 and g.open<g.up_limit
          and g.dt between ? and ? and gap between -0.015000001 and 0.080000001""",
            [lo, hi],
        )
        for t in (30, 31, 32):
            if t == 30:
                q = "select * exclude(v30,a30,log_ratio30,share30),30 as minute,open px,gap gain from main"
            else:
                q = f"""with r as (
                select ts_code,dt,max(close) filter(t={t}) px,max(high) peak,sum(vol) v,sum(amount) a
                from am where t between 31 and {t} group by 1,2 having count(*)={t-30} and count(distinct t)={t-30})
                select m.*,{t} as minute,r.px,px/pre_close-1 gain,px/open-1 rise,px/peak-1 fade,
                px*(v+v30)/(a+a30)-1 support,ln(1+a/prev_cash) log_flow
                from main m join r using(ts_code,dt)
                where v30>0 and a30>0 and v>0 and a>0 and px<up_limit and px>=open
                and px*(v+v30)>=(a+a30)-0.00001 and px>=peak*0.99-0.000001"""
            x = c.execute(q + " order by dt,ts_code").df()
            assert not x.duplicated(["dt", "ts_code"]).any()
            print(t, len(x), x.dt.min(), x.dt.max(), flush=True)
            x.to_parquet(dest / f"panel{t}.parquet", index=False)


if __name__ == "__main__":
    build(sys.argv[1] == "test")
