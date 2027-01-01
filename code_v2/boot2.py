"""v2 statistical robustness: re-account fixed schedules under 200 day-block bootstrap MEF curves,
all 35 BAs x 2019-2025, three traces (Saturn, SuperCloud, Philly)."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import sys,pickle,json,numpy as np,pandas as pd
sys.path.insert(0,ROOT+"/code"); sys.path.insert(0,ROOT+"/code_v2")
import prep2 as P; from sim import simulate, simulate_gated
from multiprocessing import Pool
SEAS={12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}
BAS=[b for b in json.load(open(ROOT+"/out_v2/bas.json"))]
dr=None
def work(yr):
    global dr
    if dr is None: dr=pickle.load(open(ROOT+"/out_v2/mef_draws.pkl","rb"))
    S=P.signals(yr); rows=[]
    TR={"Saturn":P.helios("Saturn"),"SuperCloud":P.supercloud(),"Philly":P.philly()}
    for name,tr in TR.items():
        flex=tr["dur"]>=1.0; C=float(tr["cap"]); t1=int(tr["end"])+24*7
        base=simulate(tr["sub"],tr["dur"],tr["gpus"],flex,C,S["CISO"]["aef"],0,0.0,0.1,P.H)[0][:t1]
        for ba in BAS:
            if ba=="PACW" and yr>=2022: continue
            idx=S[ba]["_idx"][:t1]; y_=idx.year.values; se=idx.month.map(SEAS).values; hr=idx.hour.values
            sch={}
            for pol,dec in [("defer","aef_fc"),("interrupt","aef_fc"),("defer","mef_SE")]:
                sch[(pol,dec)]=simulate(tr["sub"],tr["dur"],tr["gpus"],flex,C,S[ba][dec],{"defer":1,"interrupt":2}[pol],24.0,0.1,P.H)[0][:t1]
            sig=np.stack([S[ba]["aef_fc"],S[ba]["mef_SE"],S[ba]["mef_D"]])
            sch[("gated","consensus")]=simulate_gated(tr["sub"],tr["dur"],tr["gpus"],flex,C,sig,0.0,24.0,P.H)[0][:t1]
            for est in ["SE","D"]:
                B=np.zeros((200,t1)); ok=True
                for yy in np.unique(y_):
                    for s_ in range(4):
                        m=(y_==yy)&(se==s_)
                        if m.any():
                            k=(ba,int(yy),s_,est)
                            if k not in dr: ok=False; break
                            B[:,m]=dr[k][:,hr[m]]
                if not ok: continue
                B=np.clip(B,0,None); eb=B@base
                for k,o in sch.items():
                    sv=100*(1-(B@o)/eb)
                    rows.append(dict(year=yr,trace=name,ba=ba,policy=k[0],dec=k[1],est=est,mean=sv.mean(),
                        lo=np.percentile(sv,2.5),hi=np.percentile(sv,97.5),p_neg=(sv<0).mean()))
    return rows
if __name__=="__main__":
    with Pool(2) as p: res=p.map(work,list(P.T0S))
    d=pd.DataFrame([r for x in res for r in x]); d.to_csv(ROOT+"/out_v2/res_boot.csv",index=False)
    d["sig_neg"]=d.hi<0
    print(d.groupby(["policy","dec","est"]).agg(n=("mean","size"),mean=("mean","mean"),p_neg=("p_neg","mean"),sig_neg=("sig_neg","mean")).round(3))
