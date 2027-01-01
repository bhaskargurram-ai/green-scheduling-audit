"""v2 figures: policy outcomes across 1,687 cells; diurnal-agreement diagnostic."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import matplotlib.pyplot as _plt
def apply_figure_style(sizes=(9,8,7.5)):
    _plt.rcParams.update({"font.size":sizes[0],"axes.labelsize":sizes[0],"legend.fontsize":sizes[1],"xtick.labelsize":sizes[2],
        "ytick.labelsize":sizes[2],"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,
        "savefig.bbox":"tight","savefig.dpi":400,"pdf.fonttype":42})
def panel_letter(ax,letter,dx=-0.18,dy=1.02):
    ax.text(dx,dy,letter,transform=ax.transAxes,fontweight="bold",fontsize=_plt.rcParams["font.size"]+1,va="bottom")
def check_figure(*a,**k): pass
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7.5))
O=ROOT+"/out_v2/"; F=ROOT+"/paper/figs/"
SIGC={"aef":"#257de0","mef_SE":"#f47230","mef_D":"#00a884"}
SIGN={"aef":"AEF (average)","mef_SE":"MEF-SE (dispatchable)","mef_D":"MEF-D (demand)"}
MK={"aef":"o","mef_SE":"s","mef_D":"^"}
r=pd.read_csv(O+"red_main.csv")
# ---------------- Fig A
pols=[("defer:aef_or","Defer, AEF oracle"),("defer:aef_fc","Defer, AEF persistence"),("defer:aef_wk","Defer, AEF weekly"),
      ("defer:aef_ml","Defer, AEF learned"),("interrupt:aef_fc","Suspend-resume, AEF pers."),("interrupt:aef_ml","Suspend-resume, AEF learned"),
      ("gated:margin_0.1","Margin-only AEF, δ=0.1"),("defer:mef_SE","Defer, MEF-SE"),("defer:mef_D","Defer, MEF-D"),
      ("gated:consensus","Agreement gate"),("gated:consensus_ml","Agreement gate, learned AEF"),("gated:consensus_0.1","Agreement gate, δ=0.1")]
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.6,3.7),gridspec_kw=dict(width_ratios=[2.2,1],wspace=0.08),sharey=True)
y=np.arange(len(pols))[::-1]
for j,acc in enumerate(["aef","mef_SE","mef_D"]):
    m=[r[r.pol==p][f"red_{acc}"].mean() for p,_ in pols]
    lo=[r[r.pol==p][f"red_{acc}"].quantile(0.1) for p,_ in pols]; hi=[r[r.pol==p][f"red_{acc}"].quantile(0.9) for p,_ in pols]
    yy=y+(1-j)*0.24
    a1.hlines(yy,lo,hi,color=SIGC[acc],lw=1.0,alpha=0.6)
    a1.plot(m,yy,MK[acc],color=SIGC[acc],ms=4.5,label=SIGN[acc],ls="none")
a1.axvline(0,color="#444",lw=0.8)
a1.set_yticks(y); a1.set_yticklabels([l for _,l in pols]); a1.set_xlabel("Emission reduction vs FCFS (%)\n(dot: mean; bar: 10th–90th percentile)")
a1.set_xlim(min(-4.5,np.nanmin([r[r.pol==p][f"red_{a}"].quantile(0.1) for p,_ in pols for a in SIGC])-0.5),max(9.5,np.nanmax([r[r.pol==p][f"red_{a}"].quantile(0.9) for p,_ in pols for a in SIGC])+0.5)); a1.grid(axis="x",ls="--",color="#ddd",lw=0.6)
bf=[100*r[r.pol==p].backfire_any.mean() for p,_ in pols]
a2.barh(y,bf,color=["#8a8a8a" if not p.startswith("gated:consensus") else "#6a4ce2" for p,_ in pols],height=0.6)
for yi,v in zip(y,bf): a2.text(v+2,yi,f"{v:.0f}" if v>=1 else f"{v:.1f}",va="center",fontsize=7)
a2.set_xlim(0,110); a2.set_xlabel("Cases that backfire under\nat least one signal (%)"); a2.tick_params(axis="y",length=0)
a2.grid(axis="x",ls="--",color="#ddd",lw=0.6)
fig.legend(*a1.get_legend_handles_labels(),loc="upper center",ncols=3,bbox_to_anchor=(0.45,1.02))
panel_letter(a1,"a",dx=-0.5); panel_letter(a2,"b",dx=-0.08)
fig.savefig(F+"fig3_policy_outcomes.pdf"); fig.savefig(F+"fig3_policy_outcomes.png",dpi=200)
check_figure(fig,F+"fig3_policy_outcomes.png",final_width_in=7.2,min_pt=7)
# ---------------- Fig B
x=pd.read_csv(O+"mech_merged.csv").dropna(subset=["rho_SE"])
fig,(b1,b2)=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw=dict(width_ratios=[1.6,1],wspace=0.35))
b1.scatter(x.rho_SE,100*x.bf,s=9,color="#8a8a8a",alpha=0.55,lw=0)
bins=np.linspace(-1,1,9); c=(bins[:-1]+bins[1:])/2; gm=[100*x.bf[(x.rho_SE>=a)&(x.rho_SE<b)].mean() for a,b in zip(bins[:-1],bins[1:])]
gn=[((x.rho_SE>=a)&(x.rho_SE<b)).sum() for a,b in zip(bins[:-1],bins[1:])]
b1.plot(c,gm,"D-",color="#257de0",ms=4,lw=1.5,label="Bin mean")
print("bin n",gn)
b1.set_xlabel("Rank correlation of AEF and MEF-SE\ndaily profiles in the BA-year"); b1.set_ylabel("AEF-deferral cases that\nbackfire (%)")
b1.set_ylim(-5,105); b1.set_xlim(-1.05,1.05)
yr=x.groupby("year").rho_SE.describe()
b2.errorbar(yr.index,yr["50%"],yerr=[yr["50%"]-yr["25%"],yr["75%"]-yr["50%"]],fmt="o",color="#f47230",ms=4,capsize=2,lw=1)
b2.axhline(0,color="#444",lw=0.8); b2.set_xticks(list(yr.index)); b2.set_xticklabels([f"'{str(v)[2:]}" for v in yr.index])
b2.set_ylabel("Rank correlation (median, IQR)"); b2.set_xlabel("Grid year")
panel_letter(b1,"a"); panel_letter(b2,"b",dx=-0.3)
fig.savefig(F+"fig8_agreement_diagnostic.pdf"); fig.savefig(F+"fig8_agreement_diagnostic.png",dpi=200)
check_figure(fig,F+"fig8_agreement_diagnostic.png",final_width_in=7.2,min_pt=7)
