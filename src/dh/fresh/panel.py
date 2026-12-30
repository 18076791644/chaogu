"""Independent E-drive panel. Predictor whitelist excludes future bars and outcomes."""

import sys
from pathlib import Path
import duckdb
from .extract import TIMES

FEATURES = """slot gap gain drive change early distance range_to_peak rel vol5 vol20 r1 r3 r10 r30
liquid burst location wick near_high prev_board prev_limit frequency breadth dispersion median_gain
crowding revival prior_breadth prior_crowding premium""".split()


def assemble(dest):
    with duckdb.connect() as c:
        c.execute(
            "set threads=5; set memory_limit='6GB'; set preserve_insertion_order=false;pragma disable_progress_bar"
        )
        for name in ("days", "quotes"):
            c.read_parquet(str(dest / (name + ".parquet"))).create_view(name)
        if c.execute(
            "select 1 from days group by dt,ts_code having count(*)>1 limit 1"
        ).fetchone():
            raise ValueError("duplicate daily rows")
        c.execute(
            """create temp table d as with p as (
        select *, row_number() over w age,dense_rank() over(order by dt) day_id,
        close/pre_close-1 as ret, close=up_px and up_px/pre_close between 1.09 and 1.11 as board,
        exp(sum(ln(close/pre_close)) over w) as norm from days
        where pre_close>0 and close>0 window w as (partition by ts_code order by dt)),
        q as (select *,lag(board) over w prev_board,lag(board,2) over w prev_limit,
          lag(ret) over w r1,
          lag(norm) over w / lag(norm,4) over w-1 r3,
          lag(norm) over w / lag(norm,11) over w-1 r10,
          lag(norm) over w / lag(norm,31) over w-1 r30,
          stddev_pop(ret) over(w rows between 5 preceding and 1 preceding) vol5,
          stddev_pop(ret) over v vol20,
          ln(1+avg(cash) over v) liquid,
          lag(cash) over w/nullif(avg(cash) over v,0) burst,
          lag((close-low)/nullif(high-low,0)) over w location,
          lag((high-close)/pre_close) over w wick,
          lag(norm) over w/max(norm*high/close) over v-1 near_high,
          avg(board::int) over v frequency,
          lag(day_id) over w prior_id
          from p window w as (partition by ts_code order by dt),v as (w rows between 20 preceding and 1 preceding))
        select *,avg((r1>0)::int) over w prior_breadth,avg(prev_board::int) over w prior_crowding,
        avg(r1) filter(prev_limit) over w premium from q window w as (partition by dt)"""
        )
        c.execute(
            """create temp table m as select dt,ts_code,hhmm,any_value(close) px,any_value(low) lo,
          any_value(high) hi,any_value(amount)/nullif(any_value(vol),0) vwap,any_value(vol) vol
          from quotes where dt>='20240801' group by dt,ts_code,hhmm having count(*)=1"""
        )
        c.execute(
            """create temp table firstbar as select ts_code,dt,px as firstpx,
          lead(dt) over w as nxt,lead(px) over w as sale
          from m where hhmm=935 window w as (partition by ts_code order by dt)"""
        )
        c.execute(
            """create temp table targets as select f.*,d.day_id maturity,d.pre_close next_ref,
          case when b.lo>d.down_px and b.vol>=20000 and b.vwap between b.lo-.005 and b.hi+.005
          then floor(b.vwap*99.9+1e-8)/100 else f.sale*.999 end sale_fill
          from firstbar f left join d on d.ts_code=f.ts_code and d.dt=f.nxt
          left join m b on b.ts_code=f.ts_code and b.dt=f.nxt and b.hhmm=937"""
        )
        c.execute(
            f"""copy (select dt,ts_code,day_id,close,pre_close,board from d where dt>='20240801')
         to '{(dest/'marks.parquet').as_posix()}' (format parquet)"""
        )
        for i, t in enumerate(TIMES):
            prev = TIMES[max(0, i - 1)]
            c.execute(
                f"""copy (with obs as (
             select d.*, {t} as slot,s.px, s.px/pre_close-1 gain,open/pre_close-1 gap,s.px/open-1 drive,
             s.px/nullif(p.px,0)-1 change,f.firstpx/pre_close-1 early,up_px/s.px-1 distance,
             s.px/greatest(s.px,p.px,f.firstpx,open)-1 range_to_peak,
             (age>60 and up_px/pre_close between 1.09 and 1.11 and prior_id+1=day_id and
              s.px<up_px-.005 and s.px>down_px+.005 and s.px>0 and open>0 and s.px*101<12490) as eligible,
             b.lo,b.hi,b.vol,b.vwap,e.lo slow_lo,e.hi slow_hi,e.vol slow_vol,e.vwap slow_vwap,
             f.maturity,f.sale_fill,f.next_ref
             from d join m s on s.ts_code=d.ts_code and s.dt=d.dt and s.hhmm={t}
             left join m p on p.ts_code=d.ts_code and p.dt=d.dt and p.hhmm={prev}
             left join targets f on f.ts_code=d.ts_code and f.dt=d.dt
             left join m b on b.ts_code=d.ts_code and b.dt=d.dt and b.hhmm={t+2}
             left join m e on e.ts_code=d.ts_code and e.dt=d.dt and e.hhmm={t+3}
             where s.px>0 and d.open>0),
             cross_section as (select *,avg((gain>0)::int) over w breadth,stddev_pop(gain) over w dispersion,
              median(gain) over w median_gain,avg((gain>.07)::int) over w crowding,
              avg(gain) filter(prev_board) over w revival, percent_rank() over(partition by dt order by gain) rel
              from obs window w as(partition by dt))
             select dt,ts_code,day_id,eligible,px,up_px,down_px,lo,hi,vol,vwap,slow_lo,slow_hi,slow_vol,slow_vwap,
               {','.join(k+'::float as '+k for k in FEATURES)},maturity,
               case when maturity=day_id+1 and sale_fill>0 then close*sale_fill/next_ref end proceeds
             from cross_section order by dt,ts_code)
             to '{(dest/f'panel{t}.parquet').as_posix()}' (format parquet,compression zstd)"""
            )
            print(t, flush=True)


if __name__ == "__main__":
    assemble(Path(sys.argv[1]))
