"""All paper figures and summary tables, computed from the simulation outputs."""
import os; ROOT=os.environ.get("GSA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import spearmanr
O = ROOT+"/out/"; F = ROOT+"/paper/figs/"
import os; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.linestyle": "--",
                     "grid.color": "#d9d9d9", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#444444",
                     "ytick.color": "#444444", "legend.frameon": False, "figure.dpi": 200,
                     "savefig.bbox": "tight", "lines.linewidth": 1.8})
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "magenta": "#ee7fac", "violet": "#6a4ce2", "gray": "#8a8a8a", "red": "#ec4647"}
SIGC = {"aef": C["blue"], "mef_SE": C["orange"], "mef_D": C["aqua"]}
SIGN = {"aef": "AEF (average)", "mef_SE": "MEF-SE (dispatchable)", "mef_D": "MEF-D (demand)"}
DIV = LinearSegmentedColormap.from_list("div", ["#c0392b", "#ec4647", "#f6b6b6", "#efefef", "#a9cdf3", "#257de0", "#16529a"])
BAS = ["CISO", "BPAT", "SRP", "PACE", "ERCO", "SWPP", "MISO", "TVA", "SOCO", "DUK", "FPL", "PJM", "NYIS", "ISNE"]
HEL = ["Venus", "Earth", "Saturn", "Uranus"]


def sav_table(fn, keys=("year", "trace", "ba")):
    r = pd.read_csv(fn)
    if "year" not in r: r["year"] = 2023
    b = r[r.policy == "fcfs"].set_index(list(keys) + (["capf"] if "capf" in r and r.capf.nunique() > 1 else []))
    out = []
    for _, x in r[r.policy != "fcfs"].iterrows():
        k = tuple(x[c] for c in b.index.names); y = b.loc[k]
        d = {c: x[c] for c in ["year", "trace", "ba", "policy", "dec", "W", "frac", "capf", "ovh"] if c in x}
        for a in ["aef", "mef_SE", "mef_D"]:
            d[a] = 100 * (1 - x[f"dyn_{a}"] / y[f"dyn_{a}"])
            d["fac_" + a] = 100 * (1 - (x[f"dyn_{a}"] + x[f"idle_{a}"]) / (y[f"dyn_{a}"] + y[f"idle_{a}"]))
            d["abs_" + a] = y[f"dyn_{a}"] - x[f"dyn_{a}"]
            d["base_" + a] = y[f"dyn_{a}"]
        d["worst"] = min(d["aef"], d["mef_SE"], d["mef_D"])
        d["dwait"] = x.wait_mean - y.wait_mean
        d["dwait_inflex_p95"] = x.wait_inflex_p95 - y.wait_inflex_p95
        d["segs"] = x.segs_mean; d["gpuh_ratio"] = x.gpuh / y.gpuh
        out.append(d)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- Fig 2: signal atlas
def fig_signals():
    s = pd.read_parquet(O + "signals.parquet")
    m = pd.read_csv(O + "mef_table.csv")
    s23 = s[s.year == 2023]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=False)
    for ax, ba in zip(axs, ["CISO", "ERCO", "PJM", "MISO"]):
        p = s23.groupby("hour")[["aef"]].mean()
        ax.plot(p.index, p.aef, color=SIGC["aef"], marker="o", ms=2.5, label=SIGN["aef"]) if False else None
        p = s23[s23.ba == ba].groupby("hour")[["aef"]].mean()
        ax.plot(p.index, p.aef, color=SIGC["aef"], marker="o", ms=2.5, label=SIGN["aef"])
        for est, key in [("SE", "mef_SE"), ("D", "mef_D")]:
            q = m[(m.ba == ba) & (m.year == 2023) & (m.est == est)].groupby("hour")[["mef", "lo", "hi"]].mean()
            ax.plot(q.index, q.mef, color=SIGC[key], marker="s" if est == "SE" else "^", ms=2.5, label=SIGN[key])
            ax.fill_between(q.index, q.lo, q.hi, color=SIGC[key], alpha=0.18, lw=0)
        ax.set_title(ba, fontsize=9); ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xlabel("Local hour")
        ax.set_ylim(-0.1, 1.0)
    axs[0].set_ylabel("tCO$_2$/MWh")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))
    fig.savefig(F + "fig2a_signal_profiles.pdf"); fig.savefig(F + "fig2a_signal_profiles.png"); plt.close(fig)

    # per-BA disagreement statistics for all years
    rows = []
    for (ba, yr), g in s.groupby(["ba", "year"]):
        rho = []; back = []; claim = []; real = []
        for d, c in g.groupby("date"):
            if len(c) != 24 or c.aef.isna().any(): continue
            a = c.aef.values; ms = np.clip(c.mef_SE.values, 0, None)
            rho.append(spearmanr(a, ms).statistic)
            ia = a.argmin(); back.append(ms[ia] > ms.mean())
            claim.append(1 - a[ia] / a.mean()); real.append(1 - ms[ia] / ms.mean())
        rows.append(dict(ba=ba, year=yr, rho=np.nanmedian(rho), backfire_days=np.mean(back),
                         claimed=100 * np.mean(claim), realized=100 * np.mean(real)))
    st = pd.DataFrame(rows); st.to_csv(O + "signal_disagreement.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    agg = st.groupby("ba").agg(rho=("rho", "mean"), rlo=("rho", "min"), rhi=("rho", "max"),
                               bd=("backfire_days", "mean"), blo=("backfire_days", "min"), bhi=("backfire_days", "max"),
                               cl=("claimed", "mean"), re=("realized", "mean")).loc[BAS]
    y = np.arange(len(BAS))
    ax = axs[0]
    ax.hlines(y, agg.rlo, agg.rhi, color="#bbbbbb", lw=2)
    ax.plot(agg.rho, y, "o", color=C["blue"], ms=5)
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_yticks(y, BAS); ax.invert_yaxis(); ax.set_xlabel("Median within-day Spearman ρ (AEF vs MEF-SE)")
    ax = axs[1]
    ax.hlines(y, agg.cl, agg.re, color="#bbbbbb", lw=2)
    ax.plot(agg.cl, y, "o", color=C["blue"], ms=5, label="Claimed (AEF)")
    ax.plot(agg.re, y, "s", color=C["orange"], ms=5, label="Realized (MEF-SE)")
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_yticks(y, BAS); ax.invert_yaxis(); ax.set_xlabel("Reduction from running at the\nday's lowest-AEF hour (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    fig.tight_layout(); fig.savefig(F + "fig2b_signal_disagreement.pdf"); fig.savefig(F + "fig2b_signal_disagreement.png"); plt.close(fig)
    return st


# ---------------------------------------------------------------- Fig 3: decision x accounting heatmap
def fig_matrix(s):
    x = s[(s.trace.isin(HEL)) & (s.year == 2023)]
    cols = [("defer", "aef_or", "Defer\nAEF oracle"), ("defer", "aef_fc", "Defer\nAEF fcst"), ("interrupt", "aef_fc", "Susp.-res.\nAEF fcst"),
            ("defer", "mef_SE", "Defer\nMEF-SE"), ("defer", "mef_D", "Defer\nMEF-D"), ("gated", "consensus", "Agreement-\ngated")]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 3.8), sharey=True)
    vmax = 8
    for ax, acc in zip(axs, ["aef", "mef_SE", "mef_D"]):
        M = np.array([[x[(x.ba == ba) & (x.policy == p) & (x.dec == d)][acc].mean() for (p, d, _) in cols] for ba in BAS])
        im = ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=5.6, color="#191919" if abs(M[i, j]) < 5 else "white")
        ax.set_xticks(range(len(cols)), [c[2] for c in cols], rotation=90, fontsize=6.5)
        ax.set_title("Accounting signal:\n" + SIGN[acc], fontsize=7.5); ax.grid(False)
    axs[0].set_yticks(range(len(BAS)), BAS)
    cb = fig.colorbar(im, ax=axs, shrink=0.7, pad=0.01); cb.set_label("Emission reduction vs FCFS (%)\n(negative = backfire)")
    fig.savefig(F + "fig3_decision_accounting_matrix.pdf"); fig.savefig(F + "fig3_decision_accounting_matrix.png"); plt.close(fig)


# ---------------------------------------------------------------- Fig 4: waterfall
def fig_waterfall(s, cap):
    """Mean over Helios clusters x 14 BAs x 4 years. Steps for AEF-guided suspend-resume and deferral."""
    x = s[s.trace.isin(HEL)]
    def m(p, d, col): return x[(x.policy == p) & (x.dec == d)][col].mean()
    out = {}
    for pol in ["defer", "interrupt"]:
        c = cap[(cap.policy == pol) & (cap.capf == 10.0)]
        steps = [("Ideal\nclaim", c.aef.mean()),
                 ("Finite\ncapacity", m(pol, "aef_or", "aef")),
                 ("Forecast\nerror", m(pol, "aef_fc", "aef")),
                 ("Idle\npower", m(pol, "aef_fc", "fac_aef")),
                 ("Marginal\naccounting", m(pol, "aef_fc", "fac_mef_SE"))]
        out[pol] = steps
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, pol, title in zip(axs, ["defer", "interrupt"], ["Deferral (W = 24 h)", "Suspend–resume (W = 24 h)"]):
        st = out[pol]; prev = 0
        for i, (lab, v) in enumerate(st):
            if i == 0:
                ax.bar(i, v, color=C["blue"], width=0.62)
            else:
                lo, hi = min(prev, v), max(prev, v)
                ax.bar(i, hi - lo, bottom=lo, color=C["red"] if v < prev else C["aqua"], width=0.62)
                ax.plot([i - 1 + 0.31, i - 0.31], [prev, prev], color="#666", lw=0.7, ls=":")
            ax.text(i, max(v, prev if i else v, 0) + 0.12, f"{v:+.2f}", ha="center", fontsize=7)
            prev = v
        ax.bar(len(st), prev, color=C["orange"] if prev < 0 else C["aqua"], width=0.62)
        ax.text(len(st), (prev if prev > 0 else 0) + 0.12, f"{prev:+.2f}%", ha="center", fontsize=7)
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_xticks(range(len(st) + 1), [l for l, _ in st] + ["Realised"], fontsize=6.8, rotation=0)
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("Emission reduction vs FCFS (%)")
    fig.tight_layout(); fig.savefig(F + "fig4_waterfall.pdf"); fig.savefig(F + "fig4_waterfall.png"); plt.close(fig)
    return out


# ---------------------------------------------------------------- Fig 5: capacity headroom & embodied
def fig_capacity(cap):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = cap[cap.trace.isin(["Venus", "Saturn"])]
    ax = axs[0]
    for (p, d), lab, col, mk in [(("defer", "aef_fc"), "Defer (AEF)", C["blue"], "o"), (("interrupt", "aef_fc"), "Susp.-res. (AEF)", C["orange"], "s"),
                                 (("defer", "mef_SE"), "Defer (MEF-SE)", C["aqua"], "^"), (("gated", "consensus"), "Agreement-gated", C["violet"], "D")]:
        g = x[(x.policy == p) & (x.dec == d)].groupby("capf")
        ax.plot(g.aef.mean().index, g.aef.mean(), color=col, marker=mk, ms=4, label=lab)
        ax.plot(g.mef_SE.mean().index, g.mef_SE.mean(), color=col, marker=mk, ms=4, ls="--", mfc="white")
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xlabel("Installed GPU capacity / trace capacity"); ax.set_ylabel("Reduction vs FCFS (%)")
    ax.set_title("solid: AEF accounting   dashed (open): MEF-SE accounting", fontsize=7)
    ax.legend(fontsize=6.3, loc="lower left")
    # embodied break-even
    ax = axs[1]
    rows = []
    for (tr, ba), g in x[(x.policy == "defer") & (x.dec == "aef_fc")].groupby(["trace", "ba"]):
        g = g.set_index("capf")
        for cf in [1.1, 1.25, 1.5, 2.0]:
            extra_op = (g.loc[cf, "abs_aef"] - g.loc[1.0, "abs_aef"])  # tCO2 over trace period
            rows.append(dict(trace=tr, ba=ba, capf=cf, extra_op=extra_op, days=180))
    e = pd.DataFrame(rows)
    caps = {"Venus": 968, "Saturn": 2072}
    for kg, col, mk in [(160, C["aqua"], "o"), (460, C["yellow"], "s"), (700, C["red"], "^")]:
        e["emb"] = e.apply(lambda r: (r.capf - 1) * caps[r.trace] * kg / 1000 * (r.days / 365) / 5, axis=1)
        e["ratio"] = e.emb / e.extra_op.clip(lower=1e-9)
        q = e.groupby("capf").ratio.median()
        ax.plot(q.index, q.values, color=col, marker=mk, ms=4, label=f"{kg} kgCO$_2$e per GPU slot")
    ax.axhline(1, color="#444", lw=0.8, ls="--"); ax.set_yscale("log")
    ax.set_xlabel("Installed GPU capacity / trace capacity"); ax.set_ylabel("Embodied carbon of headroom /\nextra operational saving")
    ax.legend(fontsize=6.3)
    fig.tight_layout(); fig.savefig(F + "fig5_capacity.pdf"); fig.savefig(F + "fig5_capacity.png"); plt.close(fig)
    return e


# ---------------------------------------------------------------- Fig 6: delay-carbon frontier
def fig_window(w, gate):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axs[0]
    for (p, d), lab, col, mk in [(("defer", "aef_fc"), "Defer (AEF)", C["blue"], "o"), (("interrupt", "aef_fc"), "Susp.-res. (AEF)", C["orange"], "s"),
                                 (("defer", "mef_SE"), "Defer (MEF-SE)", C["aqua"], "^"), (("gated", "consensus"), "Agreement-gated", C["violet"], "D")]:
        g = w[(w.policy == p) & (w.dec == d)].groupby("W")[["worst", "dwait"]].mean()
        ax.plot(g.dwait, g.worst, color=col, marker=mk, ms=4, label=lab)
        for W, r in g.iterrows():
            if W in (6, 24, 72): ax.annotate(f"{int(W)}h", (r.dwait, r.worst), fontsize=5.5, xytext=(2, 2), textcoords="offset points", color="#555")
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xlabel("Added mean job wait (h)"); ax.set_ylabel("Worst-case reduction across\nthree signals (%)")
    ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    ax = axs[1]
    h = gate[gate.trace.isin(HEL)].copy(); h["delta"] = h.dec.str.split("_").str[1].astype(float)
    g = h.groupby("delta").agg(aef=("aef", "mean"), se=("mef_SE", "mean"), d=("mef_D", "mean"), neg=("worst", lambda v: 100 * (v < 0).mean()), mn=("worst", "min"))
    ax.plot(g.index * 100, g.aef, color=SIGC["aef"], marker="o", ms=4, label=SIGN["aef"])
    ax.plot(g.index * 100, g.se, color=SIGC["mef_SE"], marker="s", ms=4, label=SIGN["mef_SE"])
    ax.plot(g.index * 100, g.d, color=SIGC["mef_D"], marker="^", ms=4, label=SIGN["mef_D"])
    ax.plot(g.index * 100, g.mn, color="#555", marker="x", ms=4, ls=":", label="Worst single case")
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xlabel("Gate margin δ (%)"); ax.set_ylabel("Mean reduction vs FCFS (%)"); ax.legend(fontsize=6.3)
    fig.tight_layout(); fig.savefig(F + "fig6_frontier_gate.pdf"); fig.savefig(F + "fig6_frontier_gate.png"); plt.close(fig)
    return g


# ---------------------------------------------------------------- Fig 7: survey coverage
def fig_survey():
    d = pd.read_csv(O + "survey_coding.csv"); d = d[d.src == "FT"].copy()
    dims = [("xacct", "Cross-signal\naccounting"), ("idle", "Idle/static\npower"), ("emb", "Embodied carbon\nof capacity"),
            ("cap", "Finite capacity /\ncontention"), ("fc", "Forecast\nerror"), ("trace", "Real workload\ntrace"), ("gpu", "AI/GPU\nworkload"), ("fb", "Grid\nfeedback")]
    val = {"Y": 2, "P": 1, "O": 0.5, "S": 1, "N": 0, "NR": 0}
    d["score"] = sum((d[k] == "Y").astype(int) for k, _ in dims[:4])
    d = d.sort_values(["score", "year"], ascending=[False, True])
    M = np.array([[val.get(str(d.iloc[i][k]), 0) for k, _ in dims] for i in range(len(d))])
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f4f4", "#a9cdf3", "#257de0"])
    fig, ax = plt.subplots(figsize=(4.6, 4.8))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=2, aspect="auto"); ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = str(d.iloc[i][dims[j][0]]); ax.text(j, i, {"Y": "●", "P": "◐", "O": "○", "S": "◐"}.get(v, ""), ha="center", va="center", fontsize=6.5, color="#191919")
    ax.set_xticks(range(len(dims)), [l for _, l in dims], rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(d)), [f"{a} ({v} {y})" for a, v, y in zip(d.short, d.venue, d.year)], fontsize=6)
    ax.set_xticks(np.arange(-.5, len(dims), 1), minor=True); ax.set_yticks(np.arange(-.5, len(d), 1), minor=True)
    ax.grid(False, which="major"); ax.grid(which="minor", color="white", lw=1.2, ls="-"); ax.tick_params(which="minor", length=0)
    ax.set_title("● modelled   ◐ partly / discussed   ○ oracle only   blank: not modelled", fontsize=6.5)
    fig.savefig(F + "fig7_survey_coverage.pdf"); fig.savefig(F + "fig7_survey_coverage.png"); plt.close(fig)
    return d


# ---------------------------------------------------------------- Fig 1: audit framework diagram
def fig_framework():
    fig, ax = plt.subplots(figsize=(7.4, 2.9)); ax.set_xlim(0, 104); ax.set_ylim(0, 36); ax.axis("off")
    def box(x, y, w, h, t, fc, ec, fs=6.0):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color="#191919", linespacing=1.25)
    def arr(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.8))
    box(0.5, 23, 21, 10, "Public GPU job traces\nHelios: 4 clusters\nAlibaba spot-GPU 2026", "#eaf2fc", C["blue"])
    box(0.5, 2, 21, 17, "EIA-930 hourly grid data\n14 US balancing areas\n2021–2024\n\nAEF, MEF-SE, MEF-D\n(day-block bootstrap CIs)", "#eaf2fc", C["blue"])
    box(26, 8, 21, 20, "Fluid trace-driven\nGPU-cluster simulator\n(finite capacity,\nhourly slots)\n\nPolicies: FCFS, Defer,\nSuspend-resume,\nAgreement-gated", "#fff4e0", C["yellow"])
    arr(21.5, 27, 26, 22); arr(21.5, 11, 26, 14)
    chans = ["1  Forecast error", "2  Capacity contention", "3  Suspend-resume overhead", "4  Idle-power dilution", "5  Signal mismatch (AEF vs MEF)", "6  Embodied carbon of headroom"]
    for i, t in enumerate(chans):
        y = 30.5 - i * 5.6
        box(51.5, y, 25, 3.8, t, "#fdecec", C["red"], fs=6.0)
        arr(47, 18, 51.5, y + 1.9)
    ax.text(64, 35.2, "Backfire channels audited", ha="center", fontsize=6.5, color="#444")
    box(81, 19, 22.5, 14, "Audit outputs\n\nclaimed vs realised saving\nsign robustness across signals\ndelay cost, break-even", "#e6f7f2", C["aqua"])
    box(81, 2, 22.5, 13, "Remedies\n\nagreement gate (do no harm)\nreporting checklist (GSAR)", "#e6f7f2", C["aqua"])
    arr(76.5, 26, 81, 26); arr(76.5, 9, 81, 9)
    fig.savefig(F + "fig1_framework.pdf"); fig.savefig(F + "fig1_framework.png"); plt.close(fig)


if __name__ == "__main__":
    fig_framework()
    st = fig_signals()
    years = sav_table(O + "res_years.csv"); years.to_csv(O + "S_years.csv", index=False)
    main = sav_table(O + "res_main.csv"); main.to_csv(O + "S_main.csv", index=False)
    cap = sav_table(O + "res_capacity.csv"); cap.to_csv(O + "S_capacity.csv", index=False)
    win = sav_table(O + "res_window.csv"); win.to_csv(O + "S_window.csv", index=False)
    gate = sav_table(O + "res_gate.csv"); gate.to_csv(O + "S_gate.csv", index=False)
    ovh = sav_table(O + "res_overhead.csv"); ovh.to_csv(O + "S_overhead.csv", index=False)
    ff = sav_table(O + "res_flexfrac.csv"); ff.to_csv(O + "S_flexfrac.csv", index=False)
    fig_matrix(main)
    ideal = sav_table(O + "res_ideal.csv"); ideal.to_csv(O + "S_ideal.csv", index=False)
    wf = fig_waterfall(main, ideal); print("waterfall", wf)
    e = fig_capacity(cap); print(e.groupby("capf").extra_op.median())
    g = fig_window(win, gate); print(g)
    fig_survey()
    print(st.groupby("ba")[["rho", "backfire_days", "claimed", "realized"]].mean().round(3))
