"""Expanding quarterly fit using only prices observable at each checkpoint."""
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from window_study import simulate, TIMES


def candidates(x,t):
    price=x[f"p{t}"]
    features=pd.DataFrame(dict(
        gain=price/x.prev_close-1, gap=x.open/x.prev_close-1,
        drive=price/x.open-1, early=x.p935/x.open-1,
        follow=price/x.p935-1, log_price=np.log(price),
    ))
    features["breadth"]=features.gain.gt(0).groupby(x.trade_date).transform("mean")
    features["relative"]=features.gain-features.gain.groupby(x.trade_date).transform("median")
    features["strength"]=features.drive.groupby(x.trade_date).rank(pct=True)
    mask=(~x.st & x.open.gt(0) & price.lt(x.limit_up-.005)
          & features.gain.between(.02,.098) & features.drive.gt(0)
          & x.p935.gt(0) & x.prev_close.gt(0))
    return features.loc[mask]


def train(x,days,t):
    f=candidates(x,t)
    # Label at next session's 09:35. Never include future-fill flags in features.
    g=x.groupby("ts_code")
    end=g.trade_date.shift(-1)
    next_session=x.trade_date.map(dict(zip(days,days[1:])))
    y=(x.close/x[f"p{t}"]*g.p935.shift(-1)/g.prev_close.shift(-1)-1).clip(-.2,.2)
    y=y.where(end.eq(next_session) & g.prev_close.shift(-1).gt(0))
    pred=[]
    for cut,stop in zip(["20260101","20260401","20260701","20261001"],
                        ["20260401","20260701","20261001","20270101"]):
        ix=f.index
        train=ix[(end.loc[ix]<cut) & y.loc[ix].notna()]
        test=ix[x.trade_date.loc[ix].between(cut,stop,inclusive="left")]
        assert end.loc[train].max()<cut
        model=LGBMRegressor(n_estimators=55,num_leaves=10,min_child_samples=180,
                            learning_rate=.06,n_jobs=3,random_state=17,verbosity=-1)
        model.fit(f.loc[train],y.loc[train])
        out=x.loc[test,["trade_date","ts_code"]].copy()
        out["score"]=model.predict(f.loc[test])
        pred.append(out)
        print(t,cut,len(train),end.loc[train].max(),len(test),flush=True)
    return pd.concat(pred).sort_values(["trade_date","score","ts_code"],ascending=[True,False,True])


def run(path,out):
    x=pd.read_parquet(path).rename(columns={"pre_close":"prev_close","up_limit":"limit_up"})
    x.sort_values(["trade_date","ts_code"],inplace=True)
    assert not x.duplicated(["ts_code","trade_date"]).any() and not x.dup.fillna(0).gt(0).any()
    days=sorted(x.trade_date.unique())
    picks={}
    needed=set()
    for t in TIMES:
        z=train(x,days,t)
        for threshold in [.006,.008,.01]:
            top=z[z.score.ge(threshold)].groupby("trade_date").head(2)
            picks[t,(threshold,)] = top.groupby("trade_date").ts_code.agg(list).to_dict()
            needed.update(top.ts_code)
    data=([d for d in days if d>="20260101"],x[x.ts_code.isin(needed)].set_index(["trade_date","ts_code"]),picks)
    rows=[]
    for m in [(955,1005),(955,),(955,1005,1015),()]:
        for a in [(1430,1445,1450),(1445,1450),(1415,1430,1445,1450),()]:
            if not m+a:continue
            for threshold in [.008,.006,.01]:
                for stress in [False,True]:
                    r=simulate(data,m+a,(threshold,),stress)
                    del r["h2_25"]
                    r["threshold"]=r.pop("band")
                    rows.append(r)
            pd.DataFrame(rows).to_csv(out,index=False)
            print(rows[-6],flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
