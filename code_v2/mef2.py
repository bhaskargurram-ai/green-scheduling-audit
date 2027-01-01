"""v2 smooth empirical MEFs (same estimator as v1 mef.py), all qualifying BAs, 2019-2025."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import pandas as pd, numpy as np, pickle, json
from multiprocessing import Pool
from bas import TZ
O=ROOT+"/out_v2/"; K=3; NB=200
SEAS={12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}
def basis(h):
    cols=[np.ones_like(h,dtype=float)]
    for k in range(1,K+1): cols+=[np.cos(2*np.pi*k*h/24),np.sin(2*np.pi*k*h/24)]
    return np.stack(cols,1)
def design(h,dx): return np.c_[np.ones(len(h)),basis(h)*dx[:,None]]
def fit(h,dx,de): return np.linalg.lstsq(design(h,dx),de,rcond=None)[0]
def beta_of(c,h): return basis(h)@c[1:]
H=np.arange(24)
def one(ba):
    g=pd.read_parquet(O+"grid_hourly.parquet",filters=[("ba","==",ba)]).sort_values("t")
    rng=np.random.default_rng(abs(hash(ba))%2**32 if False else sum(map(ord,ba)))
    lt=g.t.dt.tz_localize("UTC").dt.tz_convert(TZ[ba])
    g["lt"]=lt.dt.tz_localize(None); g["hour"]=lt.dt.hour; g["year"]=lt.dt.year; g["date"]=lt.dt.date; g["season"]=lt.dt.month.map(SEAS)
    g["disp"]=g.gen-g.wind-g.solar
    for a,b in [("dE","co2_t"),("dD","demand_adjusted_mwh"),("dS","disp")]: g[a]=g[b].diff()
    gap=g.t.diff()!=pd.Timedelta("1h"); g.loc[gap,["dE","dD","dS"]]=np.nan
    for col in ["dE","dD","dS"]:
        s=g[col]; mu,sd=s.mean(),s.std(); g.loc[(s-mu).abs()>5*sd,col]=np.nan
    rows=[]; draws={}
    for (yr,se),c in g.groupby(["year","season"]):
        if yr<2019 or yr>2025: continue
        c=c.dropna(subset=["dE","dD","dS"])
        if len(c)<500: continue
        h=c.hour.values.astype(float); de=c.dE.values; days=c.date.values; ud=np.unique(days)
        byday={u:np.where(days==u)[0] for u in ud}
        for name,x in [("D",c.dD.values),("SE",c.dS.values)]:
            coef=fit(h,x,de); bh=beta_of(coef,H); bs=[]
            for _ in range(NB):
                idx=np.concatenate([byday[u] for u in rng.choice(ud,len(ud))])
                bs.append(beta_of(fit(h[idx],x[idx],de[idx]),H))
            bs=np.array(bs); draws[(ba,int(yr),int(se),name)]=bs.astype(np.float32)
            for hh in H: rows.append(dict(ba=ba,year=yr,season=se,hour=hh,est=name,mef=bh[hh],
                lo=np.percentile(bs[:,hh],2.5),hi=np.percentile(bs[:,hh],97.5),n=len(c)))
    mef=pd.DataFrame(rows)
    w=mef.pivot_table(index=["ba","year","season","hour"],columns="est",values="mef").reset_index().rename(columns={"D":"mef_D","SE":"mef_SE"})
    g=g.merge(w,on=["ba","year","season","hour"],how="left")
    cols=["ba","t","lt","year","season","hour","date","aef","mef_D","mef_SE","co2_t","gen","demand_adjusted_mwh","demand_forecast_mwh","coal","gas","oil","solar","wind","nuclear","hydro","interchange_adjusted_mwh"]
    return mef,draws,g[cols]
if __name__=="__main__":
    bas=json.load(open(O+"bas.json"))
    with Pool(4) as p: res=p.map(one,bas,chunksize=1)
    mef=pd.concat([r[0] for r in res]); mef.to_csv(O+"mef_table.csv",index=False)
    d={}; [d.update(r[1]) for r in res]; pickle.dump(d,open(O+"mef_draws.pkl","wb"))
    s=pd.concat([r[2] for r in res]); s.to_parquet(O+"signals.parquet")
    print(s.groupby("ba")[["aef","mef_D","mef_SE"]].mean().round(3).to_string())
