"""
Hero pedagogical figure: a six-panel walk-through of the TDA pipeline,
with a tree-vs-PIN inset showing what a phylogenetic tree must hide.

The dataset is a hand-built synthetic with a deliberate recombination loop:
  - Two parental lineages diverge from a common ancestor
  - A recombinant lineage forms at the bottom by mixing both parents
  - This produces a closed loop in genotype space

The reader sees:
  Panel A  point cloud of 30 samples coloured by lineage
  Panel B  ε-filtration at three growing radii (small, medium, large)
            B1 isolated points (β₀ = 30)
            B2 some edges, components merging  (β₀ ≈ 4, β₁ = 0)
            B3 the loop closes                  (β₀ = 1, β₁ = 1)
  Panel C  persistence diagram (with the H_1 cycle visible far from diagonal)
  Panel D  Mapper 1-skeleton with the loop annotated
  Inset E  the same data as a phylogenetic tree — recombinant collapsed,
            loop invisible
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
import matplotlib.patches as mpatches
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram
from ripser import ripser
import networkx as nx
import kmapper as km
from sklearn.cluster import DBSCAN

HERE = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(7)

# ---------------------- synthetic data with a loop ----------------------
def make_data():
    """Two parental lineages + a recombinant bridge that closes a loop."""
    pts = []; lab = []
    n_anc = 6; n_par = 8; n_rec = 6
    # ancestor cluster (top)
    pts += [(rng.normal(0, 0.18), rng.normal(2.0, 0.18)) for _ in range(n_anc)]
    lab += ["ancestor"] * n_anc
    # left parental lineage (descending left-down)
    for i in range(n_par):
        t = i / (n_par - 1)
        pts.append((-1.4*t + rng.normal(0, 0.12),
                    1.7 - 1.7*t + rng.normal(0, 0.12)))
    lab += ["lineage A"] * n_par
    # right parental lineage (descending right-down)
    for i in range(n_par):
        t = i / (n_par - 1)
        pts.append((1.4*t + rng.normal(0, 0.12),
                    1.7 - 1.7*t + rng.normal(0, 0.12)))
    lab += ["lineage B"] * n_par
    # recombinant bridge (bottom centre, samples interpolating both parents)
    for i in range(n_rec):
        t = i / (n_rec - 1)
        pts.append((-0.7 + 1.4*t + rng.normal(0, 0.14),
                    -0.6 + rng.normal(0, 0.14)))
    lab += ["recombinant"] * n_rec
    X = np.array(pts)
    return X, np.array(lab)


X, labels = make_data()
n = len(X)
D = squareform(pdist(X))

# ---------------------- persistence ----------------------
res = ripser(X, maxdim=1)
dgms = res["dgms"]

# Choose three epsilons for B1/B2/B3, tuned to the actual H1 birth time
res_for_eps = ripser(X, maxdim=1)
h1_for_eps = res_for_eps["dgms"][1]
if len(h1_for_eps):
    h1_birth = float(h1_for_eps[0, 0])
    h1_death = float(h1_for_eps[0, 1])
    eps_vals = [h1_birth * 0.30,
                h1_birth * 0.85,
                0.5 * (h1_birth + h1_death)]
else:
    eps_vals = [0.18, 0.42, 0.95]


def edges_at_eps(D, eps):
    iu, ju = np.triu_indices(D.shape[0], 1)
    mask = D[iu, ju] <= eps
    return list(zip(iu[mask].tolist(), ju[mask].tolist()))


def betti0(D, eps):
    G = nx.Graph()
    G.add_nodes_from(range(D.shape[0]))
    G.add_edges_from(edges_at_eps(D, eps))
    return nx.number_connected_components(G)


# ---------------------- Mapper ----------------------
mapper = km.KeplerMapper(verbose=0)
# 1-D lens: y-coordinate (top → bottom), so the cover sweeps across the loop
lens = X[:, 1].reshape(-1, 1)
mgraph = mapper.map(
    lens=lens,
    X=D,
    clusterer=DBSCAN(eps=0.80, min_samples=1, metric="precomputed"),
    cover=km.Cover(n_cubes=6, perc_overlap=0.65),
    precomputed=True,
)
G_map = nx.Graph()
nid = {nm: i for i, nm in enumerate(mgraph["nodes"].keys())}
node_members_map = {}
for nm, members in mgraph["nodes"].items():
    G_map.add_node(nid[nm])
    node_members_map[nid[nm]] = list(members)
for a, bs in mgraph["links"].items():
    for b in bs:
        G_map.add_edge(nid[a], nid[b])

print(f"Mapper: |V|={G_map.number_of_nodes()} |E|={G_map.number_of_edges()} "
      f"|cc|={nx.number_connected_components(G_map)}")


# ---------------------- styling ----------------------
LAB_COLORS = {
    "ancestor":    "#6a1b9a",
    "lineage A":   "#2b6cb0",
    "lineage B":   "#c53030",
    "recombinant": "#f57c00",
}
COL_LIST = [LAB_COLORS[l] for l in labels]


# ---------------------- figure ----------------------
fig = plt.figure(figsize=(15, 8.0))
gs = fig.add_gridspec(2, 6,
                      left=0.04, right=0.99, top=0.92, bottom=0.06,
                      hspace=0.38, wspace=0.32,
                      width_ratios=[1.05, 1.05, 1.05, 1.05, 1.10, 1.20])

# ---- Panel A: the data ----
axA = fig.add_subplot(gs[0, 0])
axA.scatter(X[:, 0], X[:, 1], c=COL_LIST, s=42,
            edgecolor="white", linewidth=0.9)
axA.set_title("A. Genotypes\nas points", fontsize=10, loc="left")
axA.set_xticks([]); axA.set_yticks([])
for s in ["top", "right"]: axA.spines[s].set_visible(False)
axA.set_aspect("equal")
# Lineage legend
handles = [plt.Line2D([], [], marker="o", linestyle="", color=c,
                       markersize=8, markeredgecolor="white", label=l)
           for l, c in LAB_COLORS.items()]
axA.legend(handles=handles, loc="upper center", fontsize=7,
           bbox_to_anchor=(0.5, -0.05), frameon=False, ncol=2)


# ---- Panels B1/B2/B3: ε filtration ----
def draw_filtration(ax, eps, title):
    edges = edges_at_eps(D, eps)
    for u, v in edges:
        ax.plot([X[u, 0], X[v, 0]], [X[u, 1], X[v, 1]],
                color="#888", alpha=0.45, linewidth=0.6, zorder=1)
    # ε-disk indicator (one per point, faint)
    for i in range(n):
        ax.add_patch(Circle((X[i, 0], X[i, 1]), eps/2,
                            facecolor=COL_LIST[i], alpha=0.06,
                            edgecolor="none", zorder=0))
    ax.scatter(X[:, 0], X[:, 1], c=COL_LIST, s=34,
               edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.set_aspect("equal")
    # match plot extent across panels
    ax.set_xlim(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5)
    ax.set_ylim(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5)


axB1 = fig.add_subplot(gs[0, 1])
b0_1 = betti0(D, eps_vals[0])
draw_filtration(axB1, eps_vals[0],
                f"B1. ε small — points\nβ₀ = {b0_1}, β₁ = 0")
axB2 = fig.add_subplot(gs[0, 2])
b0_2 = betti0(D, eps_vals[1])
draw_filtration(axB2, eps_vals[1],
                f"B2. ε medium — components merge\nβ₀ = {b0_2}, β₁ = 0")
axB3 = fig.add_subplot(gs[0, 3])
b0_3 = betti0(D, eps_vals[2])
# count beta_1 at eps_vals[2] from persistence
b1_alive = int(np.sum((dgms[1][:, 0] <= eps_vals[2]) &
                      (dgms[1][:, 1] > eps_vals[2])))
draw_filtration(axB3, eps_vals[2],
                f"B3. ε large — the loop closes\nβ₀ = {b0_3}, β₁ = {b1_alive}")


# ---- Panel C: persistence diagram ----
axC = fig.add_subplot(gs[0, 4])
h0 = dgms[0]; h1 = dgms[1]
h0f = h0[np.isfinite(h0[:, 1])]
lim = max(h0f[:, 1].max() if len(h0f) else 1,
          h1[:, 1].max() if len(h1) else 1) * 1.1
axC.plot([0, lim], [0, lim], "--", color="#aaa", linewidth=0.7)
if len(h0f):
    axC.scatter(h0f[:, 0], h0f[:, 1], c="#2b6cb0", s=18, alpha=0.55,
                label=f"$H_0$ ({len(h0)})")
if len(h1):
    axC.scatter(h1[:, 0], h1[:, 1], c="#c53030", s=42, alpha=0.95,
                edgecolor="white", linewidth=0.5,
                label=f"$H_1$ ({len(h1)})")
    # annotate the longest H1 bar
    longest = h1[np.argmax(h1[:, 1] - h1[:, 0])]
    axC.annotate("recombination\nloop",
                 xy=(longest[0], longest[1]),
                 xytext=(longest[0]+0.05, longest[1]-0.20),
                 fontsize=8, color="#c53030",
                 arrowprops=dict(arrowstyle="->", color="#c53030", lw=0.8))
# mark the three filtration values
for i, e in enumerate(eps_vals):
    axC.axvline(e, color="#bbb", linewidth=0.5, linestyle=":")
    axC.text(e, lim*0.02, f"B{i+1}", ha="center", fontsize=7, color="#888")
axC.set_xlabel("birth (ε)"); axC.set_ylabel("death (ε)")
axC.set_title("C. Persistence diagram\nbars away from diagonal = real shape",
              fontsize=10, loc="left")
axC.legend(loc="lower right", fontsize=8, frameon=False)
for s in ["top", "right"]: axC.spines[s].set_visible(False)
axC.set_xlim(0, lim); axC.set_ylim(0, lim)


# ---- Panel D: Mapper graph ----
axD = fig.add_subplot(gs[0, 5])
pos_map = nx.spring_layout(G_map, seed=2, k=1.0)


def map_node_color(nidx):
    members = node_members_map[nidx]
    cs = [LAB_COLORS[labels[m]] for m in members]
    # majority colour
    from collections import Counter
    common = Counter(cs).most_common(1)
    return common[0][0] if common else "#888"


for u, v in G_map.edges():
    axD.plot([pos_map[u][0], pos_map[v][0]], [pos_map[u][1], pos_map[v][1]],
             color="#888", linewidth=1.0, alpha=0.6, zorder=1)
sizes_m = [40 + 20*len(node_members_map[n]) for n in G_map.nodes()]
colors_m = [map_node_color(n) for n in G_map.nodes()]
axD.scatter([pos_map[n][0] for n in G_map.nodes()],
            [pos_map[n][1] for n in G_map.nodes()],
            s=sizes_m, c=colors_m, edgecolor="white", linewidth=0.9,
            zorder=3)
# Highlight the loop in the Mapper graph (find any cycle)
try:
    cyc = nx.find_cycle(G_map)
    cyc_nodes = [u for u, v in cyc] + [cyc[-1][1]]
    for u, v in cyc:
        axD.plot([pos_map[u][0], pos_map[v][0]], [pos_map[u][1], pos_map[v][1]],
                 color="#c53030", linewidth=2.4, alpha=0.85, zorder=2)
except nx.NetworkXNoCycle:
    pass
axD.set_title("D. Mapper graph\nthe same loop, summarised",
              fontsize=10, loc="left")
axD.set_xticks([]); axD.set_yticks([])
for s in ["top", "right", "bottom", "left"]: axD.spines[s].set_visible(False)
axD.set_aspect("equal")


# ---- Panel E: tree-vs-PIN comparison ----
axE_left = fig.add_subplot(gs[1, 0:3])
# Build a UPGMA tree on the same data
Z = linkage(pdist(X), method="average")
ddata = dendrogram(Z, ax=axE_left, color_threshold=0,
                   above_threshold_color="#444",
                   leaf_rotation=0, no_labels=True)
# Recolour leaves by lineage. Dendrogram leaves sit at positions
# 5, 15, 25, ... (multiples of 10 + 5) by default.
order = list(map(int, ddata["leaves"]))
leaf_xs = [5 + 10*i for i in range(len(order))]
for x, leaf in zip(leaf_xs, order):
    axE_left.plot(x, 0, "o", color=COL_LIST[leaf],
                  markersize=6, markeredgecolor="white", clip_on=False,
                  zorder=10)
axE_left.set_title(
    "E. Same data as a phylogenetic tree — "
    "the recombinant is forced onto a single branch and "
    "the loop is structurally invisible",
    fontsize=10, loc="left")
axE_left.set_xticks([])
axE_left.set_ylabel("distance")
for s in ["top", "right"]: axE_left.spines[s].set_visible(False)
# annotate which leaves are recombinants
rec_leaves = set(i for i, l in enumerate(labels) if l == "recombinant")
for x, leaf in zip(leaf_xs, order):
    if leaf in rec_leaves:
        axE_left.annotate("rec", (x, 0), xytext=(x, -0.05),
                          fontsize=6, ha="center", color="#f57c00")


# ---- Panel F: the Mapper PIN equivalent (already shown in panel D) ----
# Use the right side to display: left = the genotypes coloured, right = an
# explicit "PIN" rendering with the recombinant as a bridge hub.
axF = fig.add_subplot(gs[1, 3:])
# Build PIN: each unique (cluster, sample) hub-and-spoke — here we just
# show the same data but emphasise the recombinant cluster as a bridge.
# We will use the Mapper node graph but enrich it with sample-to-node spokes.
# Position:
# - place each Mapper node at pos_map (rescaled)
# - place each sample around its node(s)
posF = {}
for nidx in G_map.nodes():
    posF[("M", nidx)] = (pos_map[nidx][0]*1.6, pos_map[nidx][1]*1.6)
# put samples slightly offset from each node they belong to
for s_idx in range(n):
    nodes_with_s = [nidx for nidx in G_map.nodes()
                    if s_idx in node_members_map[nidx]]
    if nodes_with_s:
        # place at centroid + tiny random offset
        cx = np.mean([posF[("M", nidx)][0] for nidx in nodes_with_s])
        cy = np.mean([posF[("M", nidx)][1] for nidx in nodes_with_s])
        ang = 2*np.pi * (s_idx / n)
        posF[("S", s_idx)] = (cx + 0.35*np.cos(ang),
                              cy + 0.35*np.sin(ang))
# Draw Mapper-node skeleton edges
for u, v in G_map.edges():
    axF.plot([posF[("M", u)][0], posF[("M", v)][0]],
             [posF[("M", u)][1], posF[("M", v)][1]],
             color="#444", linewidth=1.5, alpha=0.6, zorder=2)
# Draw Mapper-node↔sample spokes
for s_idx in range(n):
    if ("S", s_idx) not in posF: continue
    for nidx in G_map.nodes():
        if s_idx in node_members_map[nidx]:
            axF.plot([posF[("M", nidx)][0], posF[("S", s_idx)][0]],
                     [posF[("M", nidx)][1], posF[("S", s_idx)][1]],
                     color="#bbb", linewidth=0.5, alpha=0.45, zorder=1)
# Draw Mapper nodes (large)
for nidx in G_map.nodes():
    axF.plot(posF[("M", nidx)][0], posF[("M", nidx)][1], "o",
             markersize=14, color=map_node_color(nidx),
             markeredgecolor="white", markeredgewidth=1.2, zorder=4)
# Draw samples (small)
for s_idx in range(n):
    if ("S", s_idx) not in posF: continue
    axF.plot(posF[("S", s_idx)][0], posF[("S", s_idx)][1], "o",
             markersize=5, color=COL_LIST[s_idx],
             markeredgecolor="white", markeredgewidth=0.5, zorder=5)
# Highlight the bridge: any Mapper node whose members span two lineages
bridge_nodes = []
for nidx in G_map.nodes():
    members = node_members_map[nidx]
    lineages = set(labels[m] for m in members)
    if len([l for l in lineages if l != "ancestor"]) >= 2:
        bridge_nodes.append(nidx)
for nidx in bridge_nodes:
    axF.add_patch(Circle(posF[("M", nidx)], 0.18,
                         fill=False, edgecolor="#c53030",
                         linewidth=2.0, linestyle="--", zorder=6))
if bridge_nodes:
    bx, by = posF[("M", bridge_nodes[0])]
    axF.annotate("bridge node:\nthe recombinant",
                 xy=(bx, by), xytext=(bx + 1.2, by - 0.3),
                 fontsize=9, color="#c53030",
                 arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.0))
axF.set_title(
    "F. Same data as a Point Intersection Network (PIN) — "
    "the recombinant is a high-degree bridge that closes the loop",
    fontsize=10, loc="left")
axF.set_xticks([]); axF.set_yticks([])
for s in ["top", "right", "bottom", "left"]: axF.spines[s].set_visible(False)
axF.set_aspect("equal")

# ---- Suptitle banner ----
fig.suptitle(
    "From genomes to shape: the topological data analysis pipeline at a glance",
    fontsize=13, y=0.985, x=0.04, ha="left", fontweight="bold")

out_pdf = os.path.join(HERE, "method_walkthrough.pdf")
out_png = os.path.join(HERE, "method_walkthrough.png")
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, dpi=180, bbox_inches="tight")
print(f"wrote {out_pdf}")
