"""
Confusion-matrix + effect-sizes panel.

Reframes the existing classification experiment (simulation_results.csv +
classification_results.json) into a figure that speaks directly to the
alphabet prediction:

  The framework should distinguish templates that differ in *topology*
  (e.g. K_1 clonal vs K_3 recombination) but should NOT distinguish
  templates that differ only in *selection regime* without a change in
  topology (clonal vs divergence).

The confusion matrix shows this pattern cleanly:
  - high_recomb vs low_recomb: near-perfect separation (K_3 dose-response)
  - clonal vs divergence: essentially random (same K_1 topology)

Effect sizes (Cohen's d) between pairs quantify the gap and show which
features carry the signal.

Inputs (already computed earlier in the project):
  classification_results.json    — 50-rep CV on 10-feature random forest
  simulation_results.csv         — per-rep features for all four models
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_PNG = os.path.join(HERE, "classification_panel.png")
OUT_PDF = os.path.join(HERE, "classification_panel.pdf")

with open(os.path.join(ROOT, "classification_results.json")) as f:
    R = json.load(f)
df = pd.read_csv(os.path.join(ROOT, "simulation_results.csv"))

LABELS = R["confusion_labels"]
# pretty labels
PRETTY = {"clonal": "clonal\n(K$_1$)",
          "divergence": "divergence\n(K$_1$, selection)",
          "low_recomb": "low recomb\n(K$_3$, low $\\rho$)",
          "high_recomb": "high recomb\n(K$_3$, high $\\rho$)"}
pretty_labels = [PRETTY[l] for l in LABELS]

cm = np.array(R["confusion_matrix"], dtype=float)
cm_norm = cm / cm.sum(axis=1, keepdims=True)

# -------- Cohen's d for selected feature pairs --------
FEATS = ["n_H1_bars", "total_H1", "clustering_coeff",
         "n_components", "diameter", "max_degree"]


def cohens_d(a, b):
    a = np.asarray(a); b = np.asarray(b)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1))
                 / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else 0.0


# three informative contrasts
CONTRASTS = [
    ("clonal", "divergence"),          # same topology, different selection
    ("clonal", "low_recomb"),          # topology changes
    ("low_recomb", "high_recomb"),     # dose-response along K_3
]

effect_rows = []
for a, b in CONTRASTS:
    row = dict(contrast=f"{a} vs {b}")
    for f in FEATS:
        row[f] = abs(cohens_d(df[df.model == a][f],
                              df[df.model == b][f]))
    effect_rows.append(row)
eff = pd.DataFrame(effect_rows).set_index("contrast")
print(eff.round(2))

# -------- figure --------
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2),
                         gridspec_kw=dict(width_ratios=[1.0, 1.35]))

# -- A: confusion matrix --
ax = axes[0]
im = ax.imshow(cm_norm, cmap="Reds", vmin=0, vmax=1, aspect="auto")
for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        val = cm_norm[i, j]
        ax.text(j, i, f"{cm[i, j]:.0f}\n({val*100:.0f}%)",
                ha="center", va="center",
                color="white" if val > 0.55 else "#222",
                fontsize=9)
ax.set_xticks(range(len(LABELS)))
ax.set_yticks(range(len(LABELS)))
ax.set_xticklabels(pretty_labels, fontsize=9)
ax.set_yticklabels(pretty_labels, fontsize=9)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.set_title(
    "A. Classifier confusion matrix — random-forest CV, 50 reps per model\n"
    f"overall accuracy {R['all_features_cv']*100:.0f}%  "
    f"(PH-only {R['ph_only_cv']*100:.0f}%, "
    f"graph-only {R['graph_only_cv']*100:.0f}%)",
    fontsize=10, loc="left")
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("row-normalised frequency", fontsize=9)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# -- B: effect sizes --
ax = axes[1]
y = np.arange(len(FEATS))
w = 0.26
colors = ["#9e9e9e", "#c53030", "#2b6cb0"]  # same-topology, topology-jump, dose-response
labels_for_contrast = [
    r"clonal vs divergence — same topology ($K_1$)",
    r"clonal vs low-recomb — topology change ($K_1 \to K_3$)",
    r"low-recomb vs high-recomb — dose-response along $K_3$",
]
for i, (contrast, col, lbl) in enumerate(zip(CONTRASTS, colors, labels_for_contrast)):
    a, b = contrast
    vals = [abs(cohens_d(df[df.model == a][f],
                         df[df.model == b][f])) for f in FEATS]
    ax.barh(y + (i - 1) * w, vals, height=w, color=col, label=lbl,
            edgecolor="white", linewidth=0.5)
ax.set_yticks(y)
ax.set_yticklabels([
    r"$n_{H_1}$ bars (β$_1$)",
    r"$\Pi_1$ (total $H_1$ persistence)",
    "clustering coeff",
    "n components (β$_0$)",
    "diameter",
    "max degree",
], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("|Cohen's d| between contrasted models")
ax.axvline(0.2, color="#bbb", linewidth=0.8, linestyle=":")
ax.axvline(0.5, color="#bbb", linewidth=0.8, linestyle=":")
ax.axvline(0.8, color="#bbb", linewidth=0.8, linestyle=":")
ax.text(0.2, -0.55, "small", fontsize=7.5, color="#888", ha="center")
ax.text(0.5, -0.55, "medium", fontsize=7.5, color="#888", ha="center")
ax.text(0.8, -0.55, "large", fontsize=7.5, color="#888", ha="center")
ax.set_title(
    "B. Effect sizes across contrasts — "
    "topology features (β$_1$, $\\Pi_1$) split $K_1$/$K_3$ decisively\n"
    "and scale monotonically along $K_3$, but barely separate "
    "two $K_1$ regimes",
    fontsize=10, loc="left")
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
ax.grid(axis="x", alpha=0.25)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

fig.suptitle(
    "Simulation-based validation of the alphabet — "
    "topological features separate templates by *kind* ($K_1$ vs $K_3$) "
    "and by *dose* within $K_3$, "
    "but do not spuriously split same-topology processes",
    fontsize=11.5, y=1.02)
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"wrote {OUT_PNG}")
