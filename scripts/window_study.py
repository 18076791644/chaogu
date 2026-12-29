"""Fixed-design time sensitivity study. Not a production or live return."""
import sys
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from window_data import TIMES
from dh.live.windows import rank
from dh.sim.account import fee, shares
from dh.sim.minute_fills import Policy, match


def prepare(path):
    x = pd.read_parquet(path)
    if x.duplicated(["ts_code", "trade_date"]).any() or x.dup.fillna(0).gt(0).any():
        raise ValueError("Duplicate observations")
    x.rename(columns={"pre_close":"prev_close","up_limit":"limit_up"}, inplace=True)
    x.sort_values(["trade_date","ts_code"],inplace=True)
    days = sorted(x.trade_date.unique())
    picks = {}
    needed = set()
    for t in TIMES:
        col = "p"+str(t)
        q = x[["trade_date","ts_code","open","prev_close","limit_up","st",col]].rename(columns={col:"price"})
        available = q.price.gt(0).groupby(q.trade_date).mean()
        print(t, "coverage", available.mean(), "min", available.min(), flush=True)
        for band in [(.02,.04),(.018,.042),(.022,.038),(.07,.098)]:
            # Vectorized per-session ranking using the same pure function as live.
            subset = q[q.price.gt(0) & q.trade_date.map(available).ge(.95)].copy()
            original = subset.ts_code
            subset["ts_code"] = subset.trade_date + ":" + original
            z = rank(subset,band)
            z["day"] = z.ts_code.str[:8]
            z["code"] = z.ts_code.str[9:]
            leaders = z.groupby("day").head(2)
            needed.update(leaders.code)
            picks[t,band] = leaders.groupby("day").code.agg(list).to_dict()
    return days, x[x.ts_code.isin(needed)].set_index(["trade_date","ts_code"]), picks


def execute(r,t,qty,buy,stress):
    bars = {j:SimpleNamespace(**{k:r[k+str(j)] for k in ("vol","amount","low","high")})
            for j in (t+2,t+3)}
    if not (r.limit_up > r.down_limit > 0 and r["p"+str(t)]>0):
        return 0,0
    limit = (min(round(r.limit_up*100)-1, round(r["p"+str(t)]*101)) if buy
             else max(round(r.down_limit*100)+1,round(r["p"+str(t)]*99)))
    pol = Policy(participation=.001 if stress else .005, slippage=.003 if stress else .001,
                 delay=int(stress))
    return match(bars,t+2,qty,limit,buy,pol)[:2]


def simulate(data,slots,band,stress):
    days,x,picks = data
    cash,book,nav,n,stale = 50000,{},[],0,0
    for d in days:
        for code,(qty,mark) in list(book.items()):
            if (d,code) not in x.index:
                stale+=1
                continue
            r=x.loc[d,code]
            # Synthetic total-return adjustment at today's ex-right reference.
            if r.prev_close>0:
                qty=round(qty*mark/r.prev_close)
            sold,value=execute(r,935,qty,False,stress)
            if sold:
                cash+=value-fee(value,False)
            if sold==qty:
                del book[code]
            else:
                book[code]=(qty-sold,r.prev_close)
        for t in slots:
            for code in picks[t,band].get(d,[]):
                if code in book or len(book)>=5:
                    continue
                r=x.loc[d,code]
                capital=cash+sum(q*p for q,p in book.values())
                qty=shares(min(.15*capital,cash),r["p"+str(t)]*1.01)
                if qty<100:
                    continue
                got,value=execute(r,t,qty,True,stress)
                if got:
                    cash-=value+fee(value,True)
                    assert cash>=0
                    book[code]=(got,r["p"+str(t)])
                    n+=1
        for code,(qty,mark) in list(book.items()):
            if (d,code) in x.index:
                book[code]=(qty,x.at[(d,code),"close"])
        nav.append(cash+sum(q*p for q,p in book.values()))
    v=pd.Series([50000]+nav)
    return dict(slots="-".join(map(str,slots)),band=band[0],stress=stress,buys=n,
                ret=v.iloc[-1]/50000-1,dd=(v/v.cummax()-1).min(),held=len(book),stale=stale,
                h2_25=v[sum(d<"20260101" for d in days)]/50000-1)


if __name__=="__main__":
    data=prepare(sys.argv[1])
    print(len(data[0]),data[0][0],data[0][-1],flush=True)
    result=[]
    for m in [(955,), (955,1005), (955,1005,1015), ()]:
        for a in [(1430,1445,1450),(1445,1450),(1415,1430,1445,1450),()]:
            if not m+a:
                continue
            for band in [(.02,.04),(.018,.042),(.022,.038),(.07,.098)]:
                for stress in [False,True]:
                    result.append(simulate(data,m+a,band,stress))
            pd.DataFrame(result).to_csv(sys.argv[2],index=False)
            print(result[-8],flush=True)
