"""
design_mockups_v3 — correctly target:
  ROW A : PIN (Point Intersection Network) with 3 colour groups (not 5)
          — three palette options.
  ROW B : dense 1-skeleton, transparency variants (unchanged from v2).
  ROW C : cycle overlay across densities (unchanged from v2).
  ROW D : Mapper 1-skeleton coloured by TOPOLOGICAL / feature-meaningful
          variables instead of STRUCTURE group:
             D1 — cycle-participation count (β₁-membership)
             D2 — Mapper filter value (temporal axis: day of sampling)
             D3 — node degree in the 1-skeleton
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx
from matplotlib.patches import Patch
from matplotlib.cm import ScalarMappable


# ======================================================================
# ROW A — PIN with 3 colour groups
# ======================================================================
def build_pin(n=140, n_hubs=6, seed=21):
    """Hub-and-spoke PIN: a few high-degree central vertices with many
       leaves pointing at them. Returns (G_directed, hub_set)."""
    r = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    hubs = list(range(n_hubs))
    for v in range(n_hubs, n):
        # leaf v points to one of the hubs (weighted toward first few)
        h = r.choice(hubs, p=np.array([0.35, 0.22, 0.15, 0.12, 0.09, 0.07])[:n_hubs] /
                                np.array([0.35, 0.22, 0.15, 0.12, 0.09, 0.07])[:n_hubs].sum())
        G.add_edge(v, int(h))
        # a subset of leaves also connect to a secondary hub
        if r.random() < 0.12:
            h2 = r.choice([hh for hh in hubs if hh != h])
            G.add_edge(v, int(h2))
    # a few hub-to-hub links
    for i in range(n_hubs - 1):
        if r.random() < 0.6:
            G.add_edge(hubs[i], hubs[i + 1])
    return G, hubs


def draw_pin(ax, palette, title, seed=21):
    G, hubs = build_pin(seed=seed)
    # assign each leaf to the group of its primary hub
    # hub colour = one of three depending on hub index mod 3
    hub2group = {h: (h % 3) for h in hubs}
    group = {}
    for v in G.nodes():
        if v in hubs:
            group[v] = hub2group[v]
        else:
            # group follows the primary hub it points to
            succs = list(G.successors(v))
            group[v] = hub2group[succs[0]] if succs else 0

    pos = nx.spring_layout(G.to_undirected(), seed=2, k=0.35, iterations=150)
    # draw edges faint
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='0.5',
                           width=0.35, alpha=0.35, arrows=False)
    # in-degree sets node size; leaves are small, hubs big
    indeg = dict(G.in_degree())
    sizes = [12 + 6 * indeg[v] for v in G.nodes()]
    node_colors = [palette[group[v]] for v in G.nodes()]
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_size=sizes, node_color=node_colors,
                           edgecolors='white', linewidths=0.5, alpha=0.9)
    ax.set_title(title, fontsize=9, loc='left')
    legend = [Patch(facecolor=palette[i], label=f'Group {i+1}') for i in range(3)]
    ax.legend(handles=legend, loc='lower right', fontsize=7, frameon=False)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ======================================================================
# helpers from v2
# ======================================================================
def build_guapi_mapper(seed=3):
    r = np.random.default_rng(seed)
    G = nx.Graph()
    n = 54
    G.add_nodes_from(range(n))
    for i in range(35):
        G.add_edge(i, i + 1)
    branches = [(7, [36, 37, 38]),
                (14, [39, 40]),
                (20, [41, 42, 43, 44]),
                (25, [45, 46]),
                (30, [47, 48]),
                (33, [49, 50, 51, 52, 53])]
    for anchor, kids in branches:
        prev = anchor
        for k in kids:
            G.add_edge(prev, k)
            if r.random() < 0.35:
                prev = k
    sizes = r.integers(6, 40, size=n)
    return G, sizes


def build_mapper_with_cycles(seed=3):
    """Guapi-like skeleton plus a handful of extra edges that close cycles,
       so the β₁-participation colouring has something to show."""
    G, sizes = build_guapi_mapper(seed)
    # inject cycle-closing edges
    extras = [(3, 42), (18, 46), (27, 50), (32, 52), (9, 40)]
    for a, b in extras:
        G.add_edge(a, b)
    return G, sizes


def find_fundamental_cycles(G):
    T = nx.minimum_spanning_tree(G)
    cycles = []
    for u, v in G.edges():
        if not T.has_edge(u, v):
            path = nx.shortest_path(T, u, v)
            cycles.append(path + [u])
    return cycles


def cycle_participation(G):
    cyc = find_fundamental_cycles(G)
    count = {v: 0 for v in G.nodes()}
    for c in cyc:
        for v in set(c):
            count[v] += 1
    return count


# ----------------------------------------------------------------------
# ROW B / C (unchanged logic from v2, kept compact)
# ----------------------------------------------------------------------
def build_dense_graph(n=100, m=2000, seed=11):
    r = np.random.default_rng(seed)
    G = nx.Graph(); G.add_nodes_from(range(n))
    pairs = set()
    while len(pairs) < m:
        a, b = int(r.integers(0, n)), int(r.integers(0, n))
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    G.add_edges_from(pairs)
    return G


def draw_dense(ax, edge_alpha, node_size, title):
    G = build_dense_graph(seed=11)
    pos = nx.spring_layout(G, seed=4, k=0.08, iterations=120)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='0.2',
                           width=0.3, alpha=edge_alpha)
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_size=node_size, node_color='#C0392B',
                           alpha=0.6, linewidths=0)
    ax.set_title(title, fontsize=9, loc='left')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def build_graph_for_cycles(density, seed):
    n = 62
    G = nx.random_geometric_graph(n, density, seed=seed)
    extras = [(2, 40), (7, 55), (12, 49), (18, 58),
              (25, 46), (31, 52), (5, 38), (3, 28), (9, 48)]
    for a, b in extras:
        if a < n and b < n and not G.has_edge(a, b):
            G.add_edge(a, b)
    return G


def draw_cycles(ax, density, edge_alpha, title, seed):
    G = build_graph_for_cycles(density, seed)
    pos = nx.spring_layout(G, seed=12, k=0.25, iterations=120)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='0.4',
                           width=0.35, alpha=edge_alpha)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=10,
                           node_color='#1F77B4', alpha=0.5, linewidths=0)
    cycs = find_fundamental_cycles(G)
    cycs.sort(key=len, reverse=True)
    cycle_colors = ['#D62728', '#FF7F0E', '#FFC107']
    for i, cyc in enumerate(cycs[:3]):
        edges = list(zip(cyc[:-1], cyc[1:]))
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=edges,
                               edge_color=cycle_colors[i],
                               width=2.6, alpha=0.95)
        nx.draw_networkx_nodes(G, pos, ax=ax,
                               nodelist=cyc[:-1],
                               node_size=32,
                               node_color=cycle_colors[i],
                               edgecolors='white', linewidths=0.5, alpha=0.95)
    ax.set_title(title, fontsize=9, loc='left')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ======================================================================
# ROW D — 1-skeleton coloured by meaningful variables
# ======================================================================
def draw_mapper_colored(ax, mode, title):
    G, sizes = build_mapper_with_cycles(seed=3)
    pos = nx.kamada_kawai_layout(G)
    if mode == 'cycle':
        vals = np.array([cycle_participation(G)[v] for v in G.nodes()])
        cmap = plt.get_cmap('magma')
        label = 'cycle-participation count (β₁ membership)'
    elif mode == 'filter':
        # Mapper filter = temporal sampling day (fake but plausible).
        # Use node index as proxy for time along the spine.
        vals = np.array([v for v in G.nodes()])
        cmap = plt.get_cmap('viridis')
        label = 'Mapper filter value  (sampling day →)'
    elif mode == 'degree':
        vals = np.array([G.degree(v) for v in G.nodes()])
        cmap = plt.get_cmap('plasma')
        label = 'node degree in 1-skeleton'
    else:
        raise ValueError(mode)

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#888',
                           width=0.9, alpha=0.55)
    norm = mpl.colors.Normalize(vmin=vals.min(), vmax=vals.max())
    colors = cmap(norm(vals))
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes * 4,
                           node_color=colors,
                           edgecolors='white', linewidths=0.6)
    ax.set_title(title, fontsize=9, loc='left')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    # colorbar
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, fraction=0.038, pad=0.02)
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6)


# ======================================================================
# figure
# ======================================================================
def main():
    fig, axes = plt.subplots(4, 3, figsize=(15.5, 19.5))

    pal_warm = ['#E67E22', '#2E86AB', '#8E44AD']
    pal_viridis = ['#440154', '#21918C', '#FDE725']
    pal_okabe = ['#0072B2', '#D55E00', '#009E73']

    # ROW A — PIN recolouring (3 groups, three palettes)
    draw_pin(axes[0, 0], pal_warm,
             "A1. PIN — warm palette  (3 STRUCTURE groups)")
    draw_pin(axes[0, 1], pal_viridis,
             "A2. PIN — viridis endpoints")
    draw_pin(axes[0, 2], pal_okabe,
             "A3. PIN — Okabe–Ito (CVD-safe)")

    # ROW B — dense graph transparency
    draw_dense(axes[1, 0], 0.12, 6,
               "B1. Dense 1-skeleton — edge α=0.12")
    draw_dense(axes[1, 1], 0.06, 4,
               "B2. Dense 1-skeleton — edge α=0.06")
    draw_dense(axes[1, 2], 0.18, 8,
               "B3. Dense 1-skeleton — edge α=0.18")

    # ROW C — highlighted cycles at three densities
    draw_cycles(axes[2, 0], 0.22, 0.35,
                "C1. Sparse — fundamental cycles", seed=5)
    draw_cycles(axes[2, 1], 0.32, 0.25,
                "C2. Medium — fundamental cycles", seed=5)
    draw_cycles(axes[2, 2], 0.45, 0.15,
                "C3. Dense — fundamental cycles still legible", seed=5)

    # ROW D — 1-skeleton coloured by a meaningful variable
    draw_mapper_colored(axes[3, 0], 'cycle',
                        "D1. 1-skeleton coloured by β₁-cycle participation")
    draw_mapper_colored(axes[3, 1], 'filter',
                        "D2. 1-skeleton coloured by Mapper filter (time)")
    draw_mapper_colored(axes[3, 2], 'degree',
                        "D3. 1-skeleton coloured by node degree")

    plt.suptitle("Design mock-ups v3 — A: PIN 3 groups · "
                 "B: dense edges · C: cycles · "
                 "D: 1-skeleton coloured by topological variable",
                 fontsize=11, y=0.995)
    plt.tight_layout()
    plt.savefig("design_mockups_v3.png", dpi=150, bbox_inches='tight')
    plt.savefig("design_mockups_v3.pdf", bbox_inches='tight')
    print("wrote design_mockups_v3.{png,pdf}")


if __name__ == "__main__":
    main()
