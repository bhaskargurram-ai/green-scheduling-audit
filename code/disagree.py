import os; ROOT=os.environ.get("GSA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np
from scipy.stats import spearmanr
s=pd.read_parquet(ROOT+"/out/signals.parquet"); s=s[s.year==2023]
rows=[]
for ba,g in s.groupby("ba"):
    rho=[];gain_aef=[];gain_mef_when_aef=[];gain_mef_opt=[];worse=[]
    for d,c in g.groupby("date"):
        if len(c)!=24 or c.aef.isna().any(): continue
        r=spearmanr(c.aef,c.mef_D).statistic; rho.append(r)
        ia=c.aef.values.argmin(); im=c.mef_D.values.argmin(); mm=c.mef_D.mean(); am=c.aef.mean()
        gain_aef.append(1-c.aef.values[ia]/am)
        gain_mef_when_aef.append(1-c.mef_D.values[ia]/mm)
        gain_mef_opt.append(1-c.mef_D.values[im]/mm)
        worse.append(c.mef_D.values[ia]>mm)
    rows.append(dict(ba=ba,rho_med=np.nanmedian(rho),aef_claimed=np.mean(gain_aef),mef_realized=np.mean(gain_mef_when_aef),mef_opt=np.mean(gain_mef_opt),frac_days_backfire=np.mean(worse),corr_all=s[s.ba==ba][["aef","mef_D"]].corr().iloc[0,1]))
print(pd.DataFrame(rows).round(3).to_string())
p=s.groupby(["ba","hour"])[["aef","mef_D","mef_G"]].mean().round(3)
print(p.loc[["CISO","ERCO","PJM","MISO"]].unstack(0).to_string())
