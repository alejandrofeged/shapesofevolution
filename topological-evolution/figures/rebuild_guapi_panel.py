"""
Rebuild guapi_empirical_panel.pdf with the approved design choices:
  Panel A (IBD matrix)        — unchanged content, reordered by sampling date
  Panel B (Temporal histogram) — 3 STRUCTURE groups (merged from original 5)
  Panel C (Mapper 1-skeleton)  — coloured by β₁-cycle participation (mockup D1)
  Panel D (PIN)                — 3 groups, warm palette (mockup A1)

Data source:
    mapperKD-master/examples/malaria/data/matrix.csv  (137×137 IBD matrix)
    mapperKD-master/examples/malaria/data/data.csv    (GROUP, lon, lat, day)

Design choices frozen from the approved v3 mockup:
    A-row:  warm palette   (#E67E22, #2E86AB, #8E44AD)
    B-row:  edge α = 0.12, node size 6  (not used in this panel; Guapi 1-skel
            is sparse, so α is higher)
    C-row:  red/orange/gold cycle highlights
    D-row:  magma colormap for β₁-cycle participation
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx
from matplotlib.patches import Patch
from matplotlib.cm import ScalarMappable
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.manifold import MDS
import kmapper as km

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(ROOT, "mapperKD-master", "examples", "malaria", "data")

PAL_WARM = ['#E67E22', '#2E86AB', '#8E44AD']     # 3-group warm palette
CYCLE_COLORS = ['#D62728', '#FF7F0E', '#FFC107']  # red, orange, gold


# ----------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------
def load_guapi():
    meta = pd.read_csv(os.path.join(DATA_DIR, "data.csv"))
    D = pd.read_csv(os.path.join(DATA_DIR, "matrix.csv"), header=None).values
    assert D.shape[0] == D.shape[1] == len(meta)
    # symmetrize just in case
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return meta, D


def merge_to_three_groups(meta, D):
    """Collapse the original 5 STRUCTURE groups into 3 by hierarchical
       clustering on inter-group mean distances."""
    groups = sorted(meta['GROUP'].unique())
    n = len(groups)
    G = np.zeros((n, n))
    for i, gi in enumerate(groups):
        for j, gj in enumerate(groups):
            ii = meta.index[meta['GROUP'] == gi]
            jj = meta.index[meta['GROUP'] == gj]
            G[i, j] = D[np.ix_(ii, jj)].mean()
    clust = AgglomerativeClustering(n_clusters=3, metric='precomputed',
                                    linkage='average').fit(G)
    # map original group → new 3-group label
    g2new = {g: int(clust.labels_[i]) for i, g in enumerate(groups)}
    new = meta['GROUP'].map(g2new).values
    # relabel so groups appear 0,1,2 in order of first occurrence by date
    order = meta.sort_values('day_ocurrence').index
    seen = {}
    for idx in order:
        lbl = new[idx]
        if lbl not in seen:
            seen[lbl] = len(seen)
    new = np.array([seen[x] for x in new])
    return new, g2new


# ----------------------------------------------------------------------
# Mapper
# ----------------------------------------------------------------------
def run_mapper(D, meta, n_cubes=40, perc_overlap=0.7, eps=0.15, min_samp=1):
    """Build Mapper 1-skeleton over a custom (day-of-sampling) filter."""
    # Use MDS to get a 2-D embedding for the projector, then feed day as the
    # scalar filter so the Mapper resembles the original temporal Mapper.
    mds = MDS(n_components=2, dissimilarity='precomputed', random_state=1,
              normalized_stress='auto').fit_transform(D)
    mapper = km.KeplerMapper(verbose=0)
    # custom projection: the sampling day as a 1-D lens
    lens = meta['day_ocurrence'].values.reshape(-1, 1).astype(float)
    graph = mapper.map(
        lens=lens,
        X=D,                                # pass the distance matrix as X
        clusterer=DBSCAN(eps=eps, min_samples=min_samp, metric='precomputed'),
        cover=km.Cover(n_cubes=n_cubes, perc_overlap=perc_overlap),
        precomputed=True,
    )
    # convert to networkx
    G = nx.Graph()
    node2idx = {}
    for i, (name, members) in enumerate(graph['nodes'].items()):
        G.add_node(i, members=list(members), name=name)
        node2idx[name] = i
    for a, bs in graph['links'].items():
        for b in bs:
            G.add_edge(node2idx[a], node2idx[b])
    return G, mds


def cycle_participation(G):
    """Count how many fundamental cycles each node lies on."""
    T = nx.minimum_spanning_tree(G)
    cycles = []
    for u, v in G.edges():
        if not T.has_edge(u, v):
            path = nx.shortest_path(T, u, v)
            cycles.append(path + [u])
    count = {v: 0 for v in G.nodes()}
    for c in cycles:
        for v in set(c):
            count[v] += 1
    return count, cycles


def pick_diverse_cycles(cycles, k=3, jaccard_max=0.5):
    """From fundamental cycles, pick k that are long and have low node-overlap
       with one another (Jaccard ≤ jaccard_max), so the three highlighted
       cycles read as distinct objects rather than one dense blob."""
    if not cycles:
        return []
    ranked = sorted(cycles, key=len, reverse=True)
    chosen = [ranked[0]]
    for cyc in ranked[1:]:
        s_new = set(cyc[:-1])
        ok = True
        for c in chosen:
            s = set(c[:-1])
            j = len(s & s_new) / max(1, len(s | s_new))
            if j > jaccard_max:
                ok = False
                break
        if ok:
            chosen.append(cyc)
        if len(chosen) == k:
            break
    return chosen


def dominant_group(G, labels):
    """Majority 3-group label per Mapper node (by membership vote)."""
    dom = {}
    for v in G.nodes():
        members = G.nodes[v].get('members', [])
        if members:
            grp_counts = np.bincount(labels[members], minlength=3)
            dom[v] = int(np.argmax(grp_counts))
        else:
            dom[v] = 0
    return dom


# ----------------------------------------------------------------------
# PIN from Mapper node intersections
# ----------------------------------------------------------------------
def build_pin(G_mapper, n_samples, labels):
    """For each sample, find which Mapper nodes contain it. Hub nodes are
       the Mapper nodes with largest membership. Build a directed graph
       where each sample points at its highest-intersection Mapper node."""
    # invert Mapper membership
    sample2nodes = {i: [] for i in range(n_samples)}
    for v in G_mapper.nodes():
        for m in G_mapper.nodes[v].get('members', []):
            sample2nodes[m].append(v)

    # intersection centrality κ(sample) = number of Mapper nodes containing it
    kappa = {i: len(s) for i, s in sample2nodes.items()}

    # For each Mapper node, find its star: samples whose best Mapper node is v
    PIN = nx.DiGraph()
    PIN.add_nodes_from(range(n_samples))
    for i, nodes in sample2nodes.items():
        if not nodes:
            continue
        # pick the Mapper node with the highest membership count
        best = max(nodes, key=lambda v: len(G_mapper.nodes[v].get('members', [])))
        best_members = G_mapper.nodes[best].get('members', [])
        if not best_members:
            continue
        # sample with highest intersection centrality within that node
        hub = max(best_members, key=lambda s: kappa.get(s, 0))
        if hub != i:
            PIN.add_edge(i, hub)
    return PIN, kappa


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def make_panel():
    meta, D = load_guapi()
    meta = meta.reset_index(drop=True)
    n = len(meta)

    # collapse 5 → 3 STRUCTURE groups
    labels3, g_map = merge_to_three_groups(meta, D)

    # Mapper
    G, mds = run_mapper(D, meta)

    cyc_count, fund_cycles = cycle_participation(G)
    dom = dominant_group(G, labels3)

    # PIN
    PIN, kappa = build_pin(G, n, labels3)

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(13.5, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.28,
                          wspace=0.22)

    # --- Panel A: IBD matrix ordered by sampling date ---
    axA = fig.add_subplot(gs[0, 0])
    order = meta.sort_values('day_ocurrence').index.values
    axA.imshow(D[np.ix_(order, order)], cmap='YlOrRd', aspect='auto',
               vmin=0, vmax=1)
    axA.set_title("A. IBD distance matrix (ordered by sampling date)",
                  fontsize=9, loc='left')
    axA.set_xlabel("samples", fontsize=8)
    axA.set_ylabel("samples", fontsize=8)
    axA.tick_params(axis='both', labelsize=7)
    cbar = plt.colorbar(axA.images[0], ax=axA, fraction=0.045, pad=0.02)
    cbar.set_label("IBD distance", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    # --- Panel B: Temporal distribution by 3 groups ---
    axB = fig.add_subplot(gs[0, 1])
    bins = np.arange(0, meta['day_ocurrence'].max() + 60, 50)
    for g in range(3):
        sel = meta['day_ocurrence'][labels3 == g]
        axB.hist(sel, bins=bins, color=PAL_WARM[g], alpha=0.8,
                 label=f'Group {g+1}', edgecolor='white', linewidth=0.4)
    axB.set_title("B. Temporal distribution by STRUCTURE group (3 merged)",
                  fontsize=9, loc='left')
    axB.set_xlabel("day of occurrence", fontsize=8)
    axB.set_ylabel("frequency", fontsize=8)
    axB.legend(fontsize=7, frameon=False)
    axB.tick_params(axis='both', labelsize=7)
    for s in ['top', 'right']:
        axB.spines[s].set_visible(False)

    # --- Panel C: Mapper 1-skeleton coloured by β₁-cycle participation ---
    axC = fig.add_subplot(gs[1, 0])
    pos = nx.kamada_kawai_layout(G)
    # node size = member count
    sizes = np.array([len(G.nodes[v].get('members', [])) for v in G.nodes()])
    sizes = 30 + 12 * sizes

    # edge alpha depends on graph density
    nx.draw_networkx_edges(G, pos, ax=axC, edge_color='#888',
                           width=0.9, alpha=0.55)

    vals = np.array([cyc_count[v] for v in G.nodes()])
    vmax = max(1, vals.max())
    cmap = plt.get_cmap('magma')
    norm = mpl.colors.Normalize(vmin=0, vmax=vmax)
    colors = cmap(norm(vals))
    nx.draw_networkx_nodes(G, pos, ax=axC, node_size=sizes,
                           node_color=colors,
                           edgecolors='white', linewidths=0.6)

    # highlight 3 diverse fundamental cycles (long & mutually distinct)
    picked_cycles = pick_diverse_cycles(fund_cycles, k=3, jaccard_max=0.4)
    for i, cyc in enumerate(picked_cycles):
        edges = list(zip(cyc[:-1], cyc[1:]))
        nx.draw_networkx_edges(G, pos, ax=axC, edgelist=edges,
                               edge_color=CYCLE_COLORS[i], width=2.5,
                               alpha=0.95)

    axC.set_title("C. Mapper 1-skeleton — colour = β₁-cycle participation; "
                  "top-3 cycles overlaid",
                  fontsize=9, loc='left')
    n_cyc = len(fund_cycles)
    axC.text(0.01, 0.99,
             f"nodes={G.number_of_nodes()}  edges={G.number_of_edges()}\n"
             f"β₀={nx.number_connected_components(G)}  β₁={n_cyc}",
             transform=axC.transAxes, fontsize=7, va='top',
             bbox=dict(facecolor='white', edgecolor='0.85', pad=2))
    axC.set_xticks([]); axC.set_yticks([])
    for s in axC.spines.values():
        s.set_visible(False)
    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cb = plt.colorbar(sm, ax=axC, fraction=0.035, pad=0.02)
    cb.set_label("cycle-participation count", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    # --- Panel D: PIN with 3 groups ---
    axD = fig.add_subplot(gs[1, 1])
    # Use Kamada–Kawai on the undirected PIN for a more connected layout,
    # then nudge isolated nodes with spring on top.
    PIN_u = PIN.to_undirected()
    # drop isolated nodes for the layout then re-add
    connected_nodes = [v for v in PIN_u.nodes() if PIN_u.degree(v) > 0]
    PIN_c = PIN_u.subgraph(connected_nodes).copy()
    if PIN_c.number_of_nodes() > 0:
        posD = nx.kamada_kawai_layout(PIN_c)
        # place isolated nodes around the perimeter
        iso = [v for v in PIN_u.nodes() if PIN_u.degree(v) == 0]
        if iso:
            rng = np.random.default_rng(2)
            for v in iso:
                th = rng.uniform(0, 2 * np.pi)
                posD[v] = np.array([1.25 * np.cos(th), 1.25 * np.sin(th)])
    else:
        posD = nx.spring_layout(PIN_u, seed=3)
    # edges — bump alpha and width so the hub-and-spoke structure reads
    nx.draw_networkx_edges(PIN, posD, ax=axD, edge_color='0.35',
                           width=0.55, alpha=0.55, arrows=False)
    # sizes = in-degree (intersection centrality)
    indeg = dict(PIN.in_degree())
    node_sizes = np.array([18 + 10 * indeg[v] for v in PIN.nodes()])
    node_colors = [PAL_WARM[labels3[v]] for v in PIN.nodes()]
    nx.draw_networkx_nodes(PIN, posD, ax=axD,
                           node_size=node_sizes,
                           node_color=node_colors,
                           edgecolors='white', linewidths=0.4, alpha=0.92)
    axD.set_title("D. Point Intersection Network (PIN) — 3 STRUCTURE groups",
                  fontsize=9, loc='left')
    legend = [Patch(facecolor=PAL_WARM[i], label=f'Group {i+1}') for i in range(3)]
    axD.legend(handles=legend, loc='lower right', fontsize=7, frameon=False)
    axD.set_xticks([]); axD.set_yticks([])
    for s in axD.spines.values():
        s.set_visible(False)

    plt.suptitle("Guapi Mapper + PIN — redesigned panel "
                 "(3 STRUCTURE groups, β₁-participation colouring)",
                 fontsize=11, y=0.995)
    out_png = os.path.join(HERE, "..", "guapi_empirical_panel_v2.png")
    out_pdf = os.path.join(HERE, "..", "guapi_empirical_panel_v2.pdf")
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.savefig(out_pdf, bbox_inches='tight')
    print(f"wrote {out_png}")
    print(f"wrote {out_pdf}")
    print(f"Mapper: |V|={G.number_of_nodes()} |E|={G.number_of_edges()} "
          f"β₀={nx.number_connected_components(G)} β₁={n_cyc}")


if __name__ == "__main__":
    make_panel()
