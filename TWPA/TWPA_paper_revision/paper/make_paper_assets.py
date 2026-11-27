"""Generate LaTeX tables and PDF figures for the revised TWPA paper from the experiment CSVs."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = "data"
OUT = "paper"
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)

LAB = {"fedavg": "FedAvg (non-private)", "dpfedavg": "DP-FedAvg", "dpfedavg_adaclip": "DP-FedAvg+AdaClip",
       "dpfedavg_focal": "DP-FedAvg+Focal", "dpfedprox": "DP-FedProx", "dpscaffold": "DP-SCAFFOLD",
       "dpglobaladapt": "DPSGD-Global-Adapt", "dpqffl": "DP-qFFL", "twpa": "TWPA"}
ORDER = ["fedavg", "dpfedavg", "dpfedavg_adaclip", "dpfedavg_focal", "dpfedprox", "dpscaffold",
         "dpglobaladapt", "dpqffl", "twpa"]
CLS = {"can": ["Normal", "Impersonation", "DoS", "Fuzzy"],
       "uav": ["Normal", "Blackhole", "Wormhole", "Sybil", "Flooding"]}
DSN = {"can": "CAN", "uav": "UAV"}
# palette (validated default categorical slots): blue, orange, aqua
C_DP, C_TW, C_SC, C_GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"

tex = []


def pm(m, s, scale=100, d=2):
    if pd.isna(m):
        return "--"
    s = 0 if pd.isna(s) else s
    return f"{m*scale:.{d}f} $\\pm$ {s*scale:.{d}f}"


def table(caption, label, colspec, header, rows, wide=False, note=None, fit=False):
    env = "table*" if wide else "table"
    t = [f"\\begin{{{env}}}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}"] + (["\\resizebox{\\columnwidth}{!}{%"] if fit else []) + [f"\\begin{{tabular}}{{{colspec}}}", "\\hline",
         header + " \\\\", "\\hline"]
    t += [r if r.startswith("\\hline") else r + " \\\\" for r in rows]
    t += ["\\hline", "\\end{tabular}" + ("}" if fit else "")]
    if note:
        t.append(f"\\\\[2pt]\\parbox{{\\linewidth}}{{\\scriptsize {note}}}")
    t.append(f"\\end{{{env}}}")
    tex.append("\n".join(t) + "\n")


# ---------------------------------------------------------------- Table: privacy feasibility (Exp 0)
e0 = pd.read_csv(f"{D}/exp0_privacy_budget.csv")
rows = []
KEEP = [(2, 1, "sequential"), (2, 1, "parallel"), (5, 10, "parallel"), (10, 10, "sequential"), (10, 10, "parallel"), (15, 10, "parallel")]
for (s, ev, acc) in KEEP:
    g = e0[(e0.s == s) & (e0.stats_every == ev) & (e0.accounting == acc)]
    cells = []
    for eps in [1, 2, 4, 8]:
        r = g[g.eps == eps].iloc[0]
        cells.append(f"{r.sigma0_twpa:.2f}" if r.feasible else "\\textbf{inf.}")
    tag = " (original)" if (s, ev, acc) == (2, 1, "sequential") else (" (used)" if (s, ev, acc) == (10, 10, "parallel") else "")
    rows.append(f"{s:g} & {ev} & {acc}{tag} & " + " & ".join(cells))
sig = e0.drop_duplicates("eps").set_index("eps").sigma_dpfedavg
rows.append(f"\\multicolumn{{3}}{{l}}{{DP-FedAvg (no statistics)}} & " + " & ".join(f"{sig[e]:.2f}" for e in [1, 2, 4, 8]))
table("Privacy-plan feasibility: initial DP-SGD noise multiplier $\\sigma_0$ that fits the record-level budget "
      "($\\delta=10^{-5}$, $T=60$, $q=0.05$, $E=1$). ``inf.'' = no admissible plan. The original setting "
      "($s=2$, release every round, sequential accounting) is infeasible at every $\\varepsilon$.",
      "tab:feasibility", "ccl|cccc",
      "$s$ & $R$ & Accounting & $\\varepsilon{=}1$ & $\\varepsilon{=}2$ & $\\varepsilon{=}4$ & $\\varepsilon{=}8$", rows)

# ---------------------------------------------------------------- Table: main results eps=4 (Exp 3)
s3 = pd.read_csv(f"{D}/exp3_summary.csv")
rows = []
for m in ORDER:
    eps = "eps=inf" if m == "fedavg" else "eps=4"
    cells = []
    for ds in ["can", "uav"]:
        r = s3[(s3.dataset == ds) & (s3.setting == eps) & (s3.variant == m)].iloc[0]
        cells += [pm(r.worst_recall_mean, r.worst_recall_std, d=1), pm(r.macro_f1_mean, r.macro_f1_std, d=1),
                  pm(r.far_mean, r.far_std, d=1)]
    name = LAB[m] + (" $^\\dagger$" if m == "fedavg" else "")
    rows.append(name + " & " + " & ".join(cells))
    if m == "fedavg":
        rows.append("\\hline")
table("Federated detection at $\\varepsilon=4$, $K=10$, Dirichlet $\\alpha_D=0.1$ (10 seeds, mean $\\pm$ std, \\%). "
      "WCR: worst-class recall. $^\\dagger$Non-private reference.",
      "tab:main", "l|ccc|ccc",
      "Method & \\multicolumn{3}{c|}{CAN} & \\multicolumn{3}{c}{UAV} \\\\ & WCR & Macro-F1 & FAR & WCR & Macro-F1 & FAR",
      rows, wide=True)

# ---------------------------------------------------------------- Table: WCR vs eps
rows = []
for ds in ["can", "uav"]:
    rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{DSN[ds]}}}}}")
    for m in ORDER[1:]:
        cells = []
        for e in ["1", "2", "4", "8", "inf"]:
            q = s3[(s3.dataset == ds) & (s3.setting == f"eps={e}") & (s3.variant == m)]
            cells.append(f"{q.iloc[0].worst_recall_mean*100:.1f}" if len(q) else "inf.")
        rows.append(LAB[m] + " & " + " & ".join(cells))
table("Mean worst-class recall (\\%) versus privacy budget ($K=10$, $\\alpha_D=0.1$, 10 seeds). ``inf.'': privacy plan "
      "infeasible (methods releasing statistics cannot fit $\\varepsilon=1$). $\\varepsilon=\\infty$: clipping only, no noise.",
      "tab:eps", "l|ccccc", "Method & $\\varepsilon{=}1$ & $2$ & $4$ & $8$ & $\\infty$", rows)

# ---------------------------------------------------------------- Table: per-class recall eps=4
r3 = pd.read_csv(f"{D}/exp3_raw.csv")
r3 = r3[r3.status == "ok"]
for ds in ["can", "uav"]:
    rows = []
    for m in ["dpfedavg", "dpfedprox", "dpscaffold", "dpglobaladapt", "twpa"]:
        g = r3[(r3.dataset == ds) & (r3.eps.astype(str).isin(["4", "4.0"])) & (r3.variant == m)]
        cells = [f"{g[f'rec_c{c}'].mean()*100:.1f}" for c in range(len(CLS[ds]))]
        rows.append(LAB[m] + " & " + " & ".join(cells))
    table(f"Per-class recall (\\%) on {DSN[ds]} at $\\varepsilon=4$ ($K=10$, $\\alpha_D=0.1$, mean of 10 seeds).",
          f"tab:perclass_{ds}", "l|" + "c" * len(CLS[ds]), "Method & " + " & ".join(CLS[ds]), rows, fit=(ds == "uav"))

# ---------------------------------------------------------------- Table: significance
g3 = pd.read_csv(f"{D}/exp3_significance.csv")
g3 = g3[(g3.metric == "worst_recall") & g3.other.isin(["dpfedavg", "dpfedprox", "dpscaffold", "dpglobaladapt"])]
rows = []
for ds in ["can", "uav"]:
    for e in ["eps=2", "eps=4", "eps=8"]:
        for o in ["dpfedavg", "dpscaffold"]:
            r = g3[(g3.dataset == ds) & (g3.setting == e) & (g3.other == o)].iloc[0]
            rows.append(f"{DSN[ds]} & {e.split('=')[1]} & TWPA vs {LAB[o]} & {r.mean_diff*100:+.1f} & {r.p:.3f} & {r.p_holm:.3f} & {r.cohen_dz:+.2f}")
table("Paired Wilcoxon signed-rank tests on worst-class recall (10 seeds; Holm correction within each dataset and budget). "
      "Negative $\\Delta$: TWPA worse.", "tab:sig", "cc|l|cccc",
      "Data & $\\varepsilon$ & Comparison & $\\Delta$ (pp) & $p$ & $p_{\\text{Holm}}$ & $d_z$", rows)

# ---------------------------------------------------------------- Table: heterogeneity (Exp 5)
s5 = pd.read_csv(f"{D}/exp5_summary.csv")
sets = ["K=10|dirichlet0.05", "K=10|dirichlet0.1", "K=10|dirichlet0.5", "K=10|dirichlet1.0", "K=10|pathological",
        "K=50|dirichlet0.1", "K=50|pathological", "K=100|dirichlet0.1", "K=100|pathological",
        "K=50|dropout=0.3", "K=10|feature_skew"]
meths = ["dpfedavg", "dpfedprox", "dpscaffold", "dpglobaladapt", "twpa"]
rows = []
for ds in ["can", "uav"]:
    rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{DSN[ds]}}}}}")
    for st in sets:
        q = s5[(s5.dataset == ds) & (s5.setting == st)]
        if q.empty:
            continue
        vals = {m: q[q.variant == m].worst_recall_mean.iloc[0] * 100 for m in meths}
        best = max(vals.values())
        cells = [("\\textbf{%.1f}" if v == best else "%.1f") % v for v in vals.values()]
        lab = st.replace("|", ", ").replace("dirichlet", "$\\alpha_D$=").replace("pathological", "patho.") \
            .replace("dropout=", "drop ").replace("feature_skew", "feature skew")
        rows.append(lab + " & " + " & ".join(cells))
table("Mean worst-class recall (\\%) under heterogeneity, scale and dropout at $\\varepsilon=4$ (10 seeds). Bold: best.",
      "tab:hetero", "l|ccccc", "Setting & DP-FedAvg & DP-FedProx & DP-SCAFFOLD & DPSGD-GA & TWPA", rows, wide=True)

# ---------------------------------------------------------------- Table: ablation (Exp 4)
s4 = pd.read_csv(f"{D}/exp4_summary.csv")
g4 = pd.read_csv(f"{D}/exp4_significance.csv")
g4 = g4[g4.metric == "worst_recall"]
VAR = [("dpfedavg", "DP-FedAvg (reference)"), ("full", "TWPA (full)"), ("no_tail_weighting", "w/o tail weighting ($\\lambda=0$)"),
       ("no_adaptive_noise", "w/o adaptive noise"), ("no_weight_bounds", "w/o weight bounds"), ("no_ema", "w/o EMA"),
       ("no_priority_floor", "w/o benign floor"), ("no_warmup", "w/o warm-up"), ("only_adaptive_noise", "adaptive noise only")]
rows = []
for v, name in VAR:
    cells = []
    for ds in ["can", "uav"]:
        r = s4[(s4.dataset == ds) & (s4.setting == "ablation") & (s4.variant == v)].iloc[0]
        p = g4[(g4.dataset == ds) & (g4.other == v)]
        ph = f"{p.p_holm.iloc[0]:.2f}" if len(p) else "--"
        cells += [pm(r.worst_recall_mean, r.worst_recall_std, d=1), ph]
    rows.append(name + " & " + " & ".join(cells))
table("Component ablation at $\\varepsilon=4$, $K=10$, $\\alpha_D=0.1$ (10 seeds). WCR in \\%; $p_{\\text{Holm}}$ versus full TWPA.",
      "tab:ablation", "l|cc|cc", "Variant & \\multicolumn{2}{c|}{CAN} & \\multicolumn{2}{c}{UAV} \\\\ & WCR & $p_{\\text{Holm}}$ & WCR & $p_{\\text{Holm}}$",
      rows, fit=True)

# ---------------------------------------------------------------- Table: lambda x wmax (Exp 2)
s2 = pd.read_csv(f"{D}/exp2_summary.csv")
rows = []
for ds in ["can", "uav"]:
    for lam in ["0.0", "0.25", "0.5", "0.75", "1.0"]:
        cells = []
        for wf in ["2.0", "3.0", "5.0", "10.0", "None"]:
            r = s2[(s2.dataset == ds) & (s2.setting == f"wmax={wf}") & (s2.variant == f"lam={lam}")].iloc[0]
            cells.append(f"{r.worst_recall_mean*100:.1f}")
        rows.append(f"{DSN[ds]} & {lam} & " + " & ".join(cells))
table("Sensitivity of worst-class recall (\\%) to $\\lambda$ and $w_{\\max}$ (5 seeds, $\\varepsilon=4$). Results are invariant to "
      "$w_{\\max}$ because the bound never binds (largest observed weight $\\approx 0.19 < 3/K$); increasing $\\lambda$ lowers CAN recall.",
      "tab:lambda", "cc|ccccc", "Data & $\\lambda$ & $2/K$ & $3/K$ & $5/K$ & $10/K$ & none", rows)

# ---------------------------------------------------------------- Table: overhead (Exp 8)
s8 = pd.read_csv(f"{D}/exp8_summary.csv")
r8 = pd.read_csv(f"{D}/exp8_raw.csv")
rows = []
for ds in ["can", "uav"]:
    for m in ["dpfedavg", "twpa"]:
        r = s8[(s8.dataset == ds) & (s8.variant == m)].iloc[0]
        rr = r8[(r8.dataset == ds) & (r8.variant == m)].iloc[0]
        rows.append(f"{DSN[ds]} & {LAB[m]} & {rr.oh_model_update_kb:.2f} & {int(rr.oh_stats_bytes_per_release)} & "
                    f"{r.oh_stats_bytes_per_round_mean:.1f} & {r.oh_client_time_s_mean*1000:.1f} & {r.oh_peak_mem_mb_mean:.0f}")
table("Per-client overhead (3 seeds, 20 rounds, measured on an NVIDIA GPU workstation). TWPA adds 32--40 bytes per statistics "
      "release ($\\approx0.35\\%$ of the model update in a release round; $<0.04\\%$ averaged over rounds) and $\\approx0.3\\%$ client time.", "tab:overhead", "cl|ccccc",
      "Data & Method & Update (KB) & Stats (B/release) & Stats (B/round) & Time (ms) & Mem (MB)", rows, wide=True)

# ---------------------------------------------------------------- Table: poisoning (Exp 7)
s7 = pd.read_csv(f"{D}/exp7_summary.csv")
rows = []
for ds in ["can", "uav"]:
    for mf in ["0.1", "0.2"]:
        for v, name in [("dpfedavg", "DP-FedAvg"), ("twpa|wmax=3.0|robust=False", "TWPA"), ("twpa|wmax=3.0|robust=True", "TWPA + robust stats")]:
            r = s7[(s7.dataset == ds) & (s7.setting == f"mal={mf}") & (s7.variant == v)].iloc[0]
            rows.append(f"{DSN[ds]} & {int(float(mf)*100)}\\% & {name} & {r.mal_weight_mean*100:.1f} & "
                        f"{pm(r.worst_recall_mean, r.worst_recall_std, d=1)} & {pm(r.attack_success_mean, r.attack_success_std, d=1)}")
table("Statistics-inflation plus label-flip poisoning ($\\varepsilon=4$, 5 seeds). Malicious clients report $10\\times$ inflated "
      "counts with maximal loss and flip the rarest class to benign. ``Weight'': mean aggregate weight of malicious clients (\\%).",
      "tab:poison", "cc|l|ccc", "Data & Mal. & Method & Weight & WCR & Attack success", rows, fit=True)

with open(os.path.join(OUT, "tables.tex"), "w") as f:
    f.write("% Auto-generated from experiment CSVs. Requires \\usepackage{amsmath}.\n\n" + "\n".join(tex))

# ================================================================= FIGURES
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888",
                     "legend.frameon": False, "lines.linewidth": 2, "pdf.fonttype": 42, "axes.axisbelow": True})
STY = {"dpfedavg": (C_DP, "o", "-"), "twpa": (C_TW, "s", "-"), "dpscaffold": (C_SC, "^", "-"),
       "dpfedprox": (C_GRAY, "D", ":"), "dpglobaladapt": ("#6a4ce2", "v", "--")}

# Fig A: privacy-utility
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
xs = ["1", "2", "4", "8", "inf"]
for ax, ds in zip(axs, ["can", "uav"]):
    for m in ["dpfedavg", "dpscaffold", "dpglobaladapt", "twpa"]:
        y, x = [], []
        for i, e in enumerate(xs):
            q = s3[(s3.dataset == ds) & (s3.setting == f"eps={e}") & (s3.variant == m)]
            if len(q):
                x.append(i)
                y.append(q.worst_recall_mean.iloc[0] * 100)
        c, mk, ls = STY[m]
        ax.plot(x, y, color=c, marker=mk, ls=ls, ms=5, label=LAB[m])
    fa = s3[(s3.dataset == ds) & (s3.variant == "fedavg")].worst_recall_mean.iloc[0] * 100
    ax.axhline(fa, color="#555", lw=1, ls="--")
    ax.text(0, fa - 6, "non-private FedAvg", fontsize=7, color="#555")
    ax.set_xticks(range(5), ["1", "2", "4", "8", r"$\infty$"])
    ax.set_xlabel(r"privacy budget $\varepsilon$")
    ax.set_title(DSN[ds], fontsize=9)
    ax.set_ylim(0, 105)
axs[0].set_ylabel("worst-class recall (%)")
axs[1].legend(loc="upper left", fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_privacy_utility.pdf")
fig.savefig(f"{FIG}/fig_privacy_utility.png", dpi=200)

# Fig B: learning curves eps=4
lc = pd.read_csv(f"{D}/learning_curves.csv")
lc["exp"] = lc.exp.astype(str)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
for ax, ds in zip(axs, ["can", "uav"]):
    for m in ["dpfedavg", "dpscaffold", "twpa"]:
        g = lc[(lc.exp == "3") & (lc.setting == "eps=4") & (lc.dataset == ds) & (lc.variant == m)]
        a = g.groupby("round").macro_f1.agg(["mean", "std"])
        c, mk, ls = STY[m]
        ax.plot(a.index, a["mean"] * 100, color=c, marker=mk, ms=5, label=LAB[m])
        ax.fill_between(a.index, (a["mean"] - a["std"]) * 100, (a["mean"] + a["std"]) * 100, color=c, alpha=0.12, lw=0)
    ax.set_xlabel("communication round")
    ax.set_title(f"{DSN[ds]} ($\\varepsilon=4$)", fontsize=9)
axs[0].set_ylabel("macro-F1 (%)")
axs[1].legend(loc="lower right", fontsize=7)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_learning_curves.pdf")
fig.savefig(f"{FIG}/fig_learning_curves.png", dpi=200)

# Fig C: lambda effect
r2 = pd.read_csv(f"{D}/exp2_raw.csv")
r2 = r2[(r2.status == "ok") & (r2.setting == "wmax=3.0")]
r2["lam"] = r2.variant.str.replace("lam=", "").astype(float)
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for ds, c, mk in [("can", C_DP, "o"), ("uav", C_TW, "s")]:
    a = r2[r2.dataset == ds].groupby("lam").worst_recall.agg(["mean", "sem"])
    ax.errorbar(a.index, a["mean"] * 100, yerr=a["sem"] * 100, color=c, marker=mk, ms=5, capsize=2, label=DSN[ds])
ax.set_xlabel(r"tail-weighting factor $\lambda$")
ax.set_ylabel("worst-class recall (%)")
ax.set_ylim(0, 48)
ax.legend(loc="center right")
fig.tight_layout()
fig.savefig(f"{FIG}/fig_lambda.pdf")
fig.savefig(f"{FIG}/fig_lambda.png", dpi=200)

# Fig D: weight distribution vs wmax (Exp 1)
mx, wl = [], []
with open(f"{D}/exp1_weight_logs.jsonl") as f:
    for line in f:
        rec = json.loads(line)
        if rec["variant"] != "twpa":
            continue
        for e in rec["log"]:
            if e["lam"] > 0:
                mx.append(max(e["w_pre"]))
                wl.extend(e["w_pre"])
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.hist(wl, bins=40, color=C_DP, alpha=0.85, label="client weights $w_k$")
ax.axvline(0.1, color="#555", lw=1, ls=":")
ax.text(0.105, ax.get_ylim()[1] * 0.93, "uniform $1/K$", fontsize=7, color="#555")
ax.axvline(0.3, color=C_TW, lw=2)
ax.text(0.225, ax.get_ylim()[1] * 0.6, "$w_{\\max}=3/K$", fontsize=7, color="#333")
ax.set_xlabel("aggregation weight (before clipping)")
ax.set_ylabel("count (client-rounds)")
ax.set_xlim(0, 0.33)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_weights.pdf")
fig.savefig(f"{FIG}/fig_weights.png", dpi=200)
print("max pre-clip weight observed:", max(mx))

# Fig E: Dirichlet vs pathological
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
cats = [("K=10|dirichlet0.1", "K=10\nDir 0.1"), ("K=10|pathological", "K=10\npatho."),
        ("K=50|pathological", "K=50\npatho."), ("K=100|pathological", "K=100\npatho.")]
w = 0.26
for ax, ds in zip(axs, ["can", "uav"]):
    for j, m in enumerate(["dpfedavg", "twpa", "dpscaffold"]):
        vals = [s5[(s5.dataset == ds) & (s5.setting == st) & (s5.variant == m)].worst_recall_mean.iloc[0] * 100 for st, _ in cats]
        ax.bar(np.arange(len(cats)) + (j - 1) * w, vals, w * 0.92, color=STY[m][0], label=LAB[m])
    ax.set_xticks(range(len(cats)), [c for _, c in cats], fontsize=7)
    ax.set_title(DSN[ds], fontsize=9)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("worst-class recall (%)")
axs[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIG}/fig_skew.pdf")
fig.savefig(f"{FIG}/fig_skew.png", dpi=200)
print("done")
