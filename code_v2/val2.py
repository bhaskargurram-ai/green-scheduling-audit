"""Two checks of the marginal signals against evidence not used to build them.
(1) Temporal hold-out: fit the hour-of-day x season MEF on year y-1, predict hourly emission
    changes dE_t in year y from dX_t; compare out-of-sample R^2 with predicting dE_t = AEF_t*dX_t.
(2) External level check: EPA AVERT v4.3 regional avoided-CO2 rates (2019-2023) for onshore wind
    and utility PV versus our MEFs weighted by the same BA's hourly wind / solar output."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import pandas as pd, numpy as np, json
from mef2 import fit, beta_of, SEAS
from bas import TZ
O=ROOT+"/out_v2/"
bas=json.load(open(O+"bas.json"))
rows=[]
for ba in bas:
    g=pd.read_parquet(O+"grid_hourly.parquet",filters=[("ba","==",ba)]).sort_values("t")
    lt=g.t.dt.tz_localize("UTC").dt.tz_convert(TZ[ba])
    g["hour"]=lt.dt.hour.values; g["year"]=lt.dt.year.values; g["season"]=lt.dt.month.map(SEAS).values
    g["disp"]=g.gen-g.wind-g.solar
    for a,b in [("dE","co2_t"),("dD","demand_adjusted_mwh"),("dS","disp")]: g[a]=g[b].diff()
    gap=g.t.diff()!=pd.Timedelta("1h"); g.loc[gap,["dE","dD","dS"]]=np.nan
    for col in ["dE","dD","dS"]:
        s=g[col]; mu,sd=s.mean(),s.std(); g.loc[(s-mu).abs()>5*sd,col]=np.nan
    g["aef_prev"]=g.aef.shift(1)
    g=g.dropna(subset=["dE","dD","dS","aef"])
    for yr in range(2020,2026):
        for name,xc in [("D","dD"),("SE","dS")]:
            pe=[];ae=[];ye=[]
            for se in range(4):
                tr=g[(g.year==yr-1)&(g.season==se)]; te=g[(g.year==yr)&(g.season==se)]
                if len(tr)<500 or len(te)<500: continue
                c=fit(tr.hour.values.astype(float),tr[xc].values,tr.dE.values)
                pe.append(c[0]+beta_of(c,te.hour.values.astype(float))*te[xc].values)
                ae.append(te.aef.values*te[xc].values); ye.append(te.dE.values)
            if not ye: continue
            y=np.concatenate(ye); p=np.concatenate(pe); a=np.concatenate(ae)
            sst=((y-y.mean())**2).sum()
            rows.append(dict(ba=ba,year=yr,x=name,r2_mef=1-((y-p)**2).sum()/sst,r2_aef=1-((y-a)**2).sum()/sst,n=len(y)))
ho=pd.DataFrame(rows); ho.to_csv(O+"val_holdout.csv",index=False)
print(ho.groupby("x")[["r2_mef","r2_aef"]].median().round(3)); print((ho.r2_mef>ho.r2_aef).groupby(ho.x).mean())
# --- AVERT
AV={"CISO":"California","ISNE":"New England","NYIS":"New York","ERCO":"Texas","TVA":"Tennessee","SOCO":"Southeast",
    "PJM":"Mid-Atlantic","SWPP":"Central","MISO":"Midwest","FPL":"Florida","DUK":"Carolinas","BPAT":"Northwest",
    "AZPS":"Southwest","PSCO":"Rocky Mountains"}
x=pd.ExcelFile(ROOT+"/data/avert/avert_rates.xlsx"); av=[]
for yr in range(2019,2024):
    d=pd.read_excel(x,str(yr),header=None)
    r0=d.index[d[0].astype(str).str.startswith("Avoided CO2 Rate (lb/MWh)")][0]
    hdr=d.iloc[r0+1,1:9].tolist()
    for i in range(r0+2,r0+16):
        reg=str(d.iloc[i,0]).strip()
        for k,h in enumerate(hdr):
            v=pd.to_numeric(d.iloc[i,1+k],errors="coerce")
            av.append(dict(year=yr,region=reg,res=str(h).strip(),t_per_mwh=v*0.000453592 if pd.notna(v) else np.nan))
av=pd.DataFrame(av)
s=pd.read_parquet(O+"signals.parquet",columns=["ba","year","aef","mef_SE","mef_D","wind","solar"])
out=[]
for ba,reg in AV.items():
    for yr in range(2019,2024):
        q=s[(s.ba==ba)&(s.year==yr)].dropna(subset=["aef","mef_SE","mef_D"])
        for res,w in [("Onshore Wind",q.wind),("Utility PV",q.solar)]:
            if w.sum()<=0: continue
            a=av[(av.year==yr)&(av.region==reg)&(av.res==res)].t_per_mwh
            out.append(dict(ba=ba,region=reg,year=yr,res=res,avert=a.iloc[0] if len(a) else np.nan,
                 aef=np.average(q.aef,weights=w),mef_SE=np.average(q.mef_SE,weights=w),mef_D=np.average(q.mef_D,weights=w)))
ex=pd.DataFrame(out); ex.to_csv(O+"val_avert.csv",index=False)
for c in ["aef","mef_SE","mef_D"]:
    e=ex.dropna(subset=["avert"]); print(c,"median ratio to AVERT",round((e[c]/e.avert).median(),3),
        "MAE",round((e[c]-e.avert).abs().median(),3),"corr",round(e[c].corr(e.avert),3))
