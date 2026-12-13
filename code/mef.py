"""Smooth empirical marginal emission factors.
For each BA x year x season: dE_t = c + beta(h_t) dX_t + e_t, beta(h) = b0 + sum_k a_k cos(2pi k h/24) + b_k sin(...), K=3.
X = demand (MEF_D, Hawkes 2010 style) or dispatchable generation gen-wind-solar (MEF_SE, Siler-Evans 2012 style).
Day-block bootstrap (200 reps) for 95% CIs."""
import os; ROOT=os.environ.get("GSA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np
O=ROOT+"/out/"; K=3; NB=200
TZ={"CISO":"America/Los_Angeles","BPAT":"America/Los_Angeles","PACE":"America/Denver","SRP":"America/Phoenix",
    "ERCO":"America/Chicago","MISO":"America/Chicago","SWPP":"America/Chicago","TVA":"America/Chicago",
    "PJM":"America/New_York","NYIS":"America/New_York","ISNE":"America/New_York","SOCO":"America/New_York","DUK":"America/New_York","FPL":"America/New_York"}
SEAS={12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}
def basis(h):
    cols=[np.ones_like(h,dtype=float)]
    for k in range(1,K+1): cols+= [np.cos(2*np.pi*k*h/24),np.sin(2*np.pi*k*h/24)]
    return np.stack(cols,1)
def design(h,dx): B=basis(h); return np.c_[np.ones(len(h)),B*dx[:,None]]
def fit(h,dx,de):
    return np.linalg.lstsq(design(h,dx),de,rcond=None)[0]
def beta_of(coef,h): return basis(h)@coef[1:]
d=pd.read_parquet(O+"grid_hourly.parquet").sort_values(["ba","t"])
rng=np.random.default_rng(42); rows=[]; out=[]; draws={}
H=np.arange(24)
for ba,g in d.groupby("ba"):
    g=g.copy(); lt=g.t.dt.tz_localize("UTC").dt.tz_convert(TZ[ba])
    g["lt"]=lt; g["hour"]=lt.dt.hour; g["year"]=lt.dt.year; g["date"]=lt.dt.date; g["season"]=lt.dt.month.map(SEAS)
    g["disp"]=g.gen-g.wind-g.solar
    for a,b in [("dE","co2_t"),("dD","demand_adjusted_mwh"),("dS","disp")]: g[a]=g[b].diff()
    gap=g.t.diff()!=pd.Timedelta("1h"); g.loc[gap,["dE","dD","dS"]]=np.nan
    for col in ["dE","dD","dS"]:
        s=g[col]; mu,sd=s.mean(),s.std(); g.loc[(s-mu).abs()>5*sd,col]=np.nan
    for (yr,se),c in g.groupby(["year","season"]):
        c=c.dropna(subset=["dE","dD","dS"])
        if len(c)<500: continue
        h=c.hour.values.astype(float); de=c.dE.values; days=c.date.values; ud=np.unique(days)
        byday={u:np.where(days==u)[0] for u in ud}
        for name,x in [("D",c.dD.values),("SE",c.dS.values)]:
            coef=fit(h,x,de); bh=beta_of(coef,H)
            bs=[]
            for _ in range(NB):
                pick=rng.choice(ud,len(ud)); idx=np.concatenate([byday[u] for u in pick])
                bs.append(beta_of(fit(h[idx],x[idx],de[idx]),H))
            bs=np.array(bs); draws[(ba,int(yr),int(se),name)]=bs.astype(np.float32)
            for hh in H: rows.append(dict(ba=ba,year=yr,season=se,hour=hh,est=name,mef=bh[hh],lo=np.percentile(bs[:,hh],2.5),hi=np.percentile(bs[:,hh],97.5),n=len(c)))
    out.append(g)
mef=pd.DataFrame(rows); mef.to_csv(O+"mef_table.csv",index=False)
import pickle; pickle.dump(draws,open(O+"mef_draws.pkl","wb"))
w=mef.pivot_table(index=["ba","year","season","hour"],columns="est",values="mef").reset_index().rename(columns={"D":"mef_D","SE":"mef_SE"})
g=pd.concat(out).merge(w,on=["ba","year","season","hour"],how="left")
g[["ba","t","lt","year","season","hour","date","aef","mef_D","mef_SE","co2_t","gen","demand_adjusted_mwh","coal","gas","solar","wind","nuclear","hydro","interchange_adjusted_mwh"]].to_parquet(O+"signals.parquet")
s=g[g.year==2023].groupby("ba").agg(aef=("aef","mean"),mefD=("mef_D","mean"),mefSE=("mef_SE","mean"))
print(s.round(3))
m=mef[mef.year==2023]; m["hw"]=(m.hi-m.lo)/2
print(m.groupby(["ba","est"]).hw.median().unstack().round(3))
