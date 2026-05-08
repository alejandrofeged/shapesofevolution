"""
Pedagogical figure: a real Mapper 1-skeleton with four zoomed-in callouts
that exemplify the K_1, K_2, K_3, K_4 alphabet motifs as they appear
inside actual data.

We use the Colombia/Cauca SP-resistance Mapper because its 1-skeleton is
rich enough (multi-loop, branching, tails) to carry one example of each
fundamental shape inside a single graph.

Layout: the main Mapper graph fills the left ~2/3 of the figure, with four
sub-region rectangles overlaid in muted colors. The right column shows
four zoomed panels, one per motif (K_1 tail, K_2 flare, K_3 cycle,
K_4 multi-cycle), each with its alphabet label and a one-line caption.
"""
import os, json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
import kmapper as km
from sklearn.cluster import DBSCAN

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = "/sessions/affectionate-tender-faraday/mnt/outputs"

# ----------------- load Guapi (Cauca) distance + metadata -----------------
DATA_DIR = "/sessions/affectionate-tender-faraday/mnt/mapper-methods-paper/mapperKD-master/examples/malaria/data"
meta = pd.read_csv(f"{DATA_DIR}/data.csv")
D = pd.read_csv(f"{DATA_DIR}/matrix.csv", header=None).values.astype(np.float32)
D = 0.5 * (D + D.T); np.fill_diagonal(D, 0.0)
print(f"Guapi/Cauca: {D.shape[0]} samples")

# 1-D lens: day of sampling (gives Mapper a temporal axis)
lens = meta["day_ocurrence"].values.reshape(-1, 1).astype(float)


# ----------------- build Mapper (proven params from rebuild_guapi_panel) -----------------
mapper = km.KeplerMapper(verbose=0)
graph = mapper.map(
    lens=lens,
    X=D,
    clusterer=DBSCAN(eps=0.15, min_samples=1, metric="precomputed"),
    cover=km.Cover(n_cubes=40, perc_overlap=0.7),
    precomputed=True,
)

G = nx.Graph()
node_members = {}
for i, (name, members) in enumerate(graph["nodes"].items()):
    G.add_node(i)
    node_members[i] = list(members)
node_id = {name: i for i, name in enumerate(graph["nodes"].keys())}
for a, bs in graph["links"].items():
    for b in bs:
        G.add_edge(node_id[a], node_id[b])

print(f"Mapper graph: |V|={G.number_of_nodes()} |E|={G.number_of_edges()} "
      f"|cc|={nx.number_connected_components(G)}")

# Restrict to the giant component for a clean pedagogical view — the
# isolated singletons are artifacts of the cover, not biology.
giant = max(nx.connected_components(G), key=len)
G = G.subgraph(giant).copy()
G = nx.convert_node_labels_to_integers(G, label_attribute="orig")
# remap node_members through the relabel
old_to_new = {data["orig"]: n for n, data in G.nodes(data=True)}
node_members = {old_to_new[k]: v for k, v in node_members.items()
                if k in old_to_new}
print(f"  giant component: |V|={G.number_of_nodes()} |E|={G.number_of_edges()}")


# ----------------- find motifs -----------------
def fundamental_cycles(G):
    T = nx.minimum_spanning_tree(G)
    cycles = []
    for u, v in G.edges():
        if not T.has_edge(u, v):
            path = nx.shortest_path(T, u, v)
            cycles.append(path + [u])
    return cycles


def find_tail(G, min_len=3):
    """A K_1-like motif: pick the longest geodesic path in the giant
    component and trim away segments that share vertices with the cycle
    space, leaving a chain of nodes that lives outside the loops."""
    # Get cycle vertices (avoid these for K1)
    cycle_verts = set()
    for u, v in G.edges():
        T = nx.minimum_spanning_tree(G)
        if not T.has_edge(u, v):
            cycle_verts.update(nx.shortest_path(T, u, v))
            cycle_verts.add(u); cycle_verts.add(v)
    non_cycle = [n for n in G.nodes() if n not in cycle_verts]
    if non_cycle:
        sub = G.subgraph(non_cycle)
        for cc in nx.connected_components(sub):
            if len(cc) >= min_len:
                comp = sub.subgraph(cc)
                # diameter path
                d = dict(nx.all_pairs_shortest_path_length(comp))
                ends = list(comp.nodes())
                best_pair = max(((u, v) for u in ends for v in ends if u != v),
                                key=lambda p: d[p[0]].get(p[1], -1))
                return nx.shortest_path(comp, *best_pair)
    # Fallback: longest geodesic in the giant component
    d = dict(nx.all_pairs_shortest_path_length(G))
    nodes = list(G.nodes())
    best_pair = max(((u, v) for u in nodes for v in nodes if u != v),
                    key=lambda p: d[p[0]].get(p[1], -1))
    return nx.shortest_path(G, *best_pair)[:5]


def find_flare(G, min_branches=3):
    """A K_2-like flare: a hub node (deg >= 3) with at least min_branches
    short paths radiating out."""
    candidates = [n for n in G.nodes() if G.degree(n) >= min_branches]
    best = (None, [])
    for hub in candidates:
        branches = []
        for nbr in G.neighbors(hub):
            # walk away from hub along degree-2 chain
            path = [hub, nbr]
            prev, cur = hub, nbr
            while G.degree(cur) == 2:
                nxts = [u for u in G.neighbors(cur) if u != prev]
                if not nxts:
                    break
                prev, cur = cur, nxts[0]
                path.append(cur)
                if len(path) > 6:
                    break
            branches.append(path)
        if sum(1 for b in branches if len(b) >= 2) >= min_branches:
            total = sum(len(b) for b in branches)
            if total > sum(len(b) for b in best[1]):
                best = (hub, branches)
    return best


def find_single_cycle(cycles):
    """A K_3-like single loop: shortest fundamental cycle that is well-isolated."""
    if not cycles:
        return []
    return sorted(cycles, key=len)[0]


def find_multi_cycle(cycles):
    """A K_4 / figure-eight motif: two SMALL cycles sharing exactly one
    vertex (or a short shared edge), so the union renders as two visibly
    distinct loops in the zoom panel."""
    best = []; best_score = -1
    for i, c1 in enumerate(cycles):
        s1 = set(c1[:-1])
        for c2 in cycles[i+1:]:
            s2 = set(c2[:-1])
            shared = s1 & s2
            uniq1 = s1 - s2; uniq2 = s2 - s1
            if (1 <= len(shared) <= 2 and len(uniq1) >= 2 and len(uniq2) >= 2
                    and len(s1 | s2) <= 8):
                # Prefer compact, well-separated pairs: penalise large total
                score = (len(uniq1) + len(uniq2)) - 0.5*len(s1 | s2)
                if score > best_score:
                    best_score = score
                    best = list(s1 | s2)
    return best


cycles = fundamental_cycles(G)
print(f"fundamental cycles: {len(cycles)}")

tail = find_tail(G)
hub, branches = find_flare(G)
flare_nodes = [hub] + [n for b in branches for n in b[1:]] if hub is not None else []
single = find_single_cycle(cycles)
multi = find_multi_cycle(cycles)

print(f"tail (K1): {tail}")
print(f"flare (K2): hub={hub}, n_branches={len(branches) if hub else 0}")
print(f"single cycle (K3): len={len(single)} {single}")
print(f"multi-cycle (K4): len={len(multi)} {multi}")


# ----------------- layout -----------------
# Kamada-Kawai gives good shapes for densely-connected Mapper graphs;
# fall back to spring if KK fails on disconnected pieces.
try:
    pos = nx.kamada_kawai_layout(G)
except Exception:
    pos = nx.spring_layout(G, seed=3,
                           k=2.0/np.sqrt(G.number_of_nodes()),
                           iterations=500)

# rescale so layout fills [-1, 1] roughly square
arr = np.array([pos[n] for n in G.nodes()])
arr = arr - arr.mean(axis=0)
sx = arr[:, 0].std() or 1; sy = arr[:, 1].std() or 1
arr = arr / np.array([sx, sy])
# now equalise aspect by scaling to 1.5×1.5
arr = 1.5 * arr / max(np.abs(arr).max(), 1e-6)
pos = {n: tuple(arr[i]) for i, n in enumerate(G.nodes())}


# ----------------- styling -----------------
# Guapi 5-STRUCTURE-group palette merged into 3 by hierarchical clustering.
# We use the day_ocurrence as the visual encoder (early → late) so the user
# sees temporal flow.
PAL_WARM = ['#E67E22', '#2E86AB', '#8E44AD']
MOTIF_COLORS = {
    "K1": "#3b6e8f",
    "K2": "#b07a3e",
    "K3": "#d62728",
    "K4": "#ff7f0e",
}

day_min, day_max = float(meta["day_ocurrence"].min()), float(meta["day_ocurrence"].max())
import matplotlib.cm as cm
import matplotlib.colors as mcolors
day_cmap = cm.get_cmap("magma")
day_norm = mcolors.Normalize(day_min, day_max)


def node_palette_color(node_idx):
    days = [meta.iloc[m]["day_ocurrence"] for m in node_members[node_idx]]
    if not days:
        return "#999"
    avg = float(np.mean(days))
    return day_cmap(day_norm(avg))


# ----------------- draw -----------------
fig = plt.figure(figsize=(15, 8.5))
gs = fig.add_gridspec(4, 5, left=0.02, right=0.99, top=0.92, bottom=0.04,
                      hspace=0.55, wspace=0.4,
                      width_ratios=[1, 1, 1, 0.08, 1.0])

axM = fig.add_subplot(gs[:, :3])

# All edges, faint
for u, v in G.edges():
    axM.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
             color="#bbb", alpha=0.55, linewidth=0.7, zorder=1)

# Highlight motif edges
def highlight_edges(ax, nodes, color, w=2.6, alpha=0.9, zorder=3):
    nodes = list(nodes)
    nset = set(nodes)
    for u, v in G.edges():
        if u in nset and v in nset:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                    color=color, alpha=alpha, linewidth=w, zorder=zorder)

highlight_edges(axM, tail, MOTIF_COLORS["K1"])
highlight_edges(axM, flare_nodes, MOTIF_COLORS["K2"])
highlight_edges(axM, single, MOTIF_COLORS["K3"], w=3.0)
highlight_edges(axM, multi, MOTIF_COLORS["K4"], w=3.0)

# Nodes — color by SP-resistance composition, size by member count
sizes = np.array([20 + 12*len(node_members[n]) for n in G.nodes()])
colors = [node_palette_color(n) for n in G.nodes()]
xs = np.array([pos[n][0] for n in G.nodes()])
ys = np.array([pos[n][1] for n in G.nodes()])
axM.scatter(xs, ys, s=sizes, c=colors, edgecolor="white",
            linewidth=0.8, zorder=4)

# Bounding rectangles around motifs
def motif_bbox(nodes, pad=0.04):
    if not nodes:
        return None
    arr = np.array([pos[n] for n in nodes])
    x0, y0 = arr.min(axis=0) - pad
    x1, y1 = arr.max(axis=0) + pad
    return x0, y0, x1 - x0, y1 - y0

motif_specs = [
    ("K1", tail,        "K$_1$ tail — clonal lineage"),
    ("K2", flare_nodes, "K$_2$ flare — lineage divergence"),
    ("K3", single,      "K$_3$ cycle — recombination loop"),
    ("K4", multi,       "K$_4$ multi-loop — multi-origin"),
]
for label, nodes, _ in motif_specs:
    bb = motif_bbox(nodes)
    if bb:
        x0, y0, w, h = bb
        rect = mpatches.FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.015",
            ec=MOTIF_COLORS[label], fc="none",
            linewidth=1.6, linestyle="--", alpha=0.85, zorder=2)
        axM.add_patch(rect)
        axM.text(x0 + w/2, y0 + h + 0.02, label,
                 ha="center", va="bottom",
                 color=MOTIF_COLORS[label], fontsize=11, fontweight="bold",
                 zorder=5)

axM.set_title(
    "A real Mapper 1-skeleton "
    f"(Guapi/Cauca \\textit{{P. falciparum}}, $n={D.shape[0]}$, "
    "day-of-sampling lens) contains every fundamental shape of the "
    "alphabet as a local motif",
    fontsize=11.0, loc="left", pad=10)
axM.set_xticks([]); axM.set_yticks([])
for s in ["top", "right", "bottom", "left"]:
    axM.spines[s].set_visible(False)
axM.set_aspect("equal")

# Legend (resistance + motifs)
# Day-of-sampling colourbar
sm = ScalarMappable(cmap=day_cmap, norm=day_norm)
sm.set_array([])
cbar_ax = fig.add_axes([0.10, 0.03, 0.30, 0.012])
cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
cbar.set_label("day of sampling (early → late)", fontsize=8)
cbar.ax.tick_params(labelsize=7)

# ------------------ Zoom panels ------------------
def draw_zoom(ax, nodes, color, label, caption):
    """Draw a zoomed view of a motif in its own axes."""
    if not nodes:
        ax.text(0.5, 0.5, "(no motif)", ha="center", va="center",
                transform=ax.transAxes, color="#888")
        ax.axis("off")
        return
    nset = set(nodes)
    # include all neighbours of motif nodes that are also in nset, so edges
    # are not lost when the motif is a path (subgraph would already include them)
    sub = G.subgraph(nset).copy()
    if sub.number_of_edges() == 0:
        # likely path nodes weren't directly connected; use original positions
        spos = {n: pos[n] for n in nodes}
    else:
        # Kamada-Kawai is excellent for small motifs; falls back to spring
        try:
            spos = nx.kamada_kawai_layout(sub)
        except Exception:
            spos = nx.spring_layout(sub, seed=0,
                                    k=2.0/np.sqrt(max(len(sub), 1)),
                                    iterations=200)
    # edges
    for u, v in sub.edges():
        ax.plot([spos[u][0], spos[v][0]], [spos[u][1], spos[v][1]],
                color=color, linewidth=2.4, alpha=0.9, zorder=2)
    # nodes
    sx = np.array([spos[n][0] for n in sub.nodes()])
    sy = np.array([spos[n][1] for n in sub.nodes()])
    sc = [node_palette_color(n) for n in sub.nodes()]
    sz = [40 + 18*len(node_members[n]) for n in sub.nodes()]
    ax.scatter(sx, sy, s=sz, c=sc, edgecolor=color, linewidth=1.5, zorder=3)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ["top", "right", "bottom", "left"]:
        ax.spines[s].set_color(color)
        ax.spines[s].set_linewidth(1.4)
    ax.set_title(label, fontsize=12, loc="left", color=color, fontweight="bold")
    ax.text(0.5, -0.08, caption, transform=ax.transAxes,
            ha="center", va="top", fontsize=8.5, color="#333", style="italic")
    ax.set_aspect("equal")
    # margin
    margin = 0.08
    sxr = float(np.ptp(sx)); syr = float(np.ptp(sy))
    ax.set_xlim(sx.min() - margin*(sxr+1e-3), sx.max() + margin*(sxr+1e-3))
    ax.set_ylim(sy.min() - margin*(syr+1e-3), sy.max() + margin*(syr+1e-3))


zoom_specs = [
    ("K$_1$", tail, MOTIF_COLORS["K1"],
     "clonal expansion: $\\beta_1=0$, $\\beta_0=1$"),
    ("K$_2$", flare_nodes, MOTIF_COLORS["K2"],
     "lineage divergence: tree-like, $\\beta_1=0$"),
    ("K$_3$", single, MOTIF_COLORS["K3"],
     "recombination: a single $\\beta_1$ cycle closes"),
    ("K$_4$", multi, MOTIF_COLORS["K4"],
     "multi-origin admixture: $\\beta_1\\geq 2$ overlapping cycles"),
]
for i, (lbl, nodes, col, cap) in enumerate(zoom_specs):
    ax = fig.add_subplot(gs[i, 4])
    draw_zoom(ax, nodes, col, lbl, cap)

# (suptitle removed — the per-axes title carries the message and avoids overlap)

out_pdf = os.path.join(HERE, "alphabet_zoom_panel.pdf")
out_png = os.path.join(HERE, "alphabet_zoom_panel.png")
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, dpi=180, bbox_inches="tight")
print(f"wrote {out_pdf}")
