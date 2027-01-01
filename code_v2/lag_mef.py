"""Decision MEFs without look-ahead: for each year y, the MEF curves fitted on y-1 (lag) and on the
mean of y-3..y-1 (lag3), by BA, season and hour. Writes out_v2/signals_lag.parquet, used by
`python run2.py lag 2020,...,2025` (and LAG3=1 OUTTAG=_lag3 for the 3-year variant)."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import pandas as pd
O=ROOT+"/out_v2/"
m=pd.read_csv(O+"mef_table.csv").pivot_table(index=["ba","year","season","hour"],columns="est",values="mef").reset_index()
l1=m.copy(); l1["year"]+=1; l1=l1.rename(columns={"D":"mef_D_lag","SE":"mef_SE_lag"})
rows=[]
for y in range(2020,2027):
    p=m[(m.year<y)&(m.year>=y-3)].groupby(["ba","season","hour"])[["D","SE"]].mean().reset_index(); p["year"]=y; rows.append(p)
l3=pd.concat(rows).rename(columns={"D":"mef_D_lag3","SE":"mef_SE_lag3"})
s=pd.read_parquet(O+"signals.parquet",columns=["ba","lt","year","season","hour"])
s=s.merge(l1,on=["ba","year","season","hour"],how="left").merge(l3,on=["ba","year","season","hour"],how="left")
s[["ba","lt","mef_SE_lag","mef_D_lag","mef_SE_lag3","mef_D_lag3"]].to_parquet(O+"signals_lag.parquet")
