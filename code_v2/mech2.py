"""Where and why AEF-guided shifting backfires: per BA-year diurnal agreement between AEF and MEF."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import pandas as pd, numpy as np, sys
sys.path.insert(0,ROOT+"/code_v2"); import prep2
O=ROOT+"/out_v2/"
s=pd.read_parquet(O+"signals.parquet",columns=["ba","lt","hour","aef","mef_SE","mef_D","solar","wind","gen","coal","gas"])
rows=[]
for yr,t0 in prep2.T0S.items():
    T0=pd.Timestamp(t0); w=s[(s["lt"]>=T0)&(s["lt"]<T0+pd.Timedelta(days=215))]
    for ba,g in w.groupby("ba"):
        p=g.groupby("hour")[["aef","mef_SE","mef_D"]].mean()
        rows.append(dict(ba=ba,year=yr,rho_SE=p.aef.corr(p.mef_SE,method="spearman"),rho_D=p.aef.corr(p.mef_D,method="spearman"),
            solar=g.solar.sum()/g.gen.sum(),wind=g.wind.sum()/g.gen.sum(),coal=g.coal.sum()/g.gen.sum(),gas=g.gas.sum()/g.gen.sum(),
            aef_min_hr=int(p.aef.idxmin()),mefSE_min_hr=int(p.mef_SE.idxmin())))
m=pd.DataFrame(rows); m.to_csv(O+"mech_ba_year.csv",index=False)
r=pd.read_csv(O+"red_main.csv")
x=r[r.pol=="defer:aef_fc"].groupby(["ba","year"]).agg(bf=("backfire","mean"),se=("red_mef_SE","median"),aef=("red_aef","median")).reset_index().merge(m,on=["ba","year"])
print(x[["bf","se","rho_SE","rho_D","solar","wind","coal","gas"]].corr(method="spearman").round(2).loc[["bf","se"]])
x["rho_bin"]=pd.cut(x.rho_SE,[-1.01,-0.3,0.3,1.01],labels=["anti (<-0.3)","weak","aligned (>0.3)"])
print(x.groupby("rho_bin",observed=True).agg(n=("ba","size"),bf=("bf","mean"),se=("se","median")).round(2))
print(m.groupby("year")[["rho_SE","solar"]].median().round(2))
x.to_csv(O+"mech_merged.csv",index=False)
