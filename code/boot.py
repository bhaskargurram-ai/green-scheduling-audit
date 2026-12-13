"""Statistical robustness: re-account fixed schedules under 200 bootstrap MEF curves."""
import os; ROOT=os.environ.get("GSA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,pickle,numpy as np,pandas as pd
sys.path.insert(0,ROOT+"/code")
from prep import *; from sim import simulate, simulate_gated
SEAS={12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}
dr=pickle.load(open(ROOT+"/out/mef_draws.pkl","rb"))
S=signals(2023); P=0.4*1.2
BAS=["CISO","ERCO","PJM","MISO","SWPP","NYIS","ISNE","BPAT","SOCO","DUK","TVA","PACE","SRP","FPL"]
rows=[]
for name in ["Saturn","Venus","Uranus","Earth"]:
    tr=helios(name); flex=tr["dur"]>=1.0; C=float(tr["cap"]); t1=int(tr["end"])+24*7
    base=simulate(tr["sub"],tr["dur"],tr["gpus"],flex,C,S["CISO"]["aef"],0,0.0,0.1,H)[0][:t1]
    for ba in BAS:
        idx=S[ba]["_idx"][:t1]; yr=idx.year.values; se=idx.month.map(SEAS).values; hr=idx.hour.values
        scheds={}
        for pol,dec in [("defer","aef_fc"),("interrupt","aef_fc"),("defer","mef_SE")]:
            scheds[(pol,dec)]=simulate(tr["sub"],tr["dur"],tr["gpus"],flex,C,S[ba][dec],{"defer":1,"interrupt":2}[pol],24.0,0.1,H)[0][:t1]
        sig=np.stack([S[ba]["aef_fc"],S[ba]["mef_SE"],S[ba]["mef_D"]])
        scheds[("gated","consensus")]=simulate_gated(tr["sub"],tr["dur"],tr["gpus"],flex,C,sig,0.0,24.0,H)[0][:t1]
        for est in ["SE","D"]:
            B=np.zeros((200,t1))
            for y in np.unique(yr):
                for s_ in range(4):
                    m=(yr==y)&(se==s_)
                    if m.any(): B[:,m]=dr[(ba,int(y),s_,est)][:,hr[m]]
            B=np.clip(B,0,None)
            eb=B@base
            for k,o in scheds.items():
                sv=100*(1-(B@o)/eb)
                rows.append(dict(trace=name,ba=ba,policy=k[0],dec=k[1],est=est,mean=sv.mean(),lo=np.percentile(sv,2.5),hi=np.percentile(sv,97.5),p_neg=(sv<0).mean()))
pd.DataFrame(rows).to_csv(ROOT+"/out/res_boot.csv",index=False)
print(pd.DataFrame(rows).groupby(["policy","dec","est"])[["mean","lo","hi","p_neg"]].mean().round(2))
