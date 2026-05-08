"""
design_mockups_v2 — iterate on the three proposals with variations so the
user can pick a style before applying to real data.

Layout (3 rows x 3 cols):
  row 1 : Guapi Mapper 1-skeleton with three 3-colour palettes
  row 2 : dense Cambodia/SEA-style graph at three edge-transparency levels
  row 3 : highlighted fundamental cycles in three densities (sparse, medium,
          dense), to check that the overlay reads on all of them.
"""
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Patch

rng = np.random.default_rng(7)


# ----------------------------------------------------------------------
# helper: Guapi-style Mapper skeleton (spine + side branches)
# ----------------------------------------------------------------------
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


def assign_three_groups(G, pos):
    xs = np.array([pos[v][0] for v in G.nodes()])
    q1, q2 = np.quantile(xs, [1/3, 2/3])
    return {v: (0 if pos[v][0] < q1
                else 1 if pos[v][0] < q2
                else 2) for v in G.nodes()}


def draw_guapi(ax, palette, title):
    G, sizes = build_guapi_mapper(seed=3)
    pos = nx.kamada_kawai_layout(G)
    grp = assign_three_groups(G, pos)
    colors = [palette[grp[v]] for v in G.nodes()]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#888', width=0.9, alpha=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_size=sizes * 4,
                           node_color=colors,
                           edgecolors='white', linewidths=0.6)
    ax.set_title(title, fontsize=9, loc='left')
    legend = [Patch(facecolor=palette[i], label=f'Group {i+1}') for i in range(3)]
    ax.legend(handles=legend, loc='lower right', fontsize=7, frameon=False)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ----------------------------------------------------------------------
# helper: dense graph like Cambodia mid-sweep (V=100, |E|~2k)
# ----------------------------------------------------------------------
def build_dense_graph(n=100, m=2000, seed=11):
    r = np.random.default_rng(seed)
    G = nx.Graph()
    G.add_nodes_from(range(n))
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


# ----------------------------------------------------------------------
# helper: graph at three densities with cycles highlighted
# ----------------------------------------------------------------------
def build_graph_for_cycles(density, seed):
    r = np.random.default_rng(seed)
    n = 62
    G = nx.random_geometric_graph(n, density, seed=seed)
    # add a handful of long-range edges to guarantee cycles of varying length
    extras = [(2, 40), (7, 55), (12, 49), (18, 58),
              (25, 46), (31, 52), (5, 38), (3, 28), (9, 48)]
    for a, b in extras:
        if a < n and b < n and not G.has_edge(a, b):
            G.add_edge(a, b)
    return G


def find_long_cycles(G, k=3):
    T = nx.minimum_spanning_tree(G)
    cycles = []
    for u, v in G.edges():
        if not T.has_edge(u, v):
            try:
                path = nx.shortest_path(T, u, v)
                cyc = path + [u]
                cycles.append(cyc)
            except nx.NetworkXNoPath:
                pass
    cycles.sort(key=len, reverse=True)
    return cycles[:k]


def draw_cycles(ax, density, edge_alpha, title, seed):
    G = build_graph_for_cycles(density, seed)
    pos = nx.spring_layout(G, seed=12, k=0.25, iterations=120)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='0.4',
                           width=0.35, alpha=edge_alpha)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=10,
                           node_color='#1F77B4', alpha=0.5, linewidths=0)
    cycs = find_long_cycles(G, k=3)
    cycle_colors = ['#D62728', '#FF7F0E', '#FFC107']
    for i, cyc in enumerate(cycs):
        edges = list(zip(cyc[:-1], cyc[1:]))
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=edges,
                               edge_color=cycle_colors[i],
                               width=2.6, alpha=0.95)
        nx.draw_networkx_nodes(G, pos, ax=ax,
                               nodelist=cyc[:-1],
                               node_size=32,
                               node_color=cycle_colors[i],
                               edgecolors='white', linewidths=0.5,
                               alpha=0.95)
    ax.set_title(title, fontsize=9, loc='left')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ----------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------
def main():
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 14.5))

    # ROW 1: Guapi palette variants
    pal_warm = ['#E67E22', '#2E86AB', '#8E44AD']      # orange / blue / purple
    pal_viridis = ['#440154', '#21918C', '#FDE725']   # viridis endpoints
    pal_okabe = ['#0072B2', '#D55E00', '#009E73']     # Okabe–Ito (CVD-safe)

    draw_guapi(axes[0, 0], pal_warm,
               "A1. Guapi — warm palette (orange/blue/purple)")
    draw_guapi(axes[0, 1], pal_viridis,
               "A2. Guapi — viridis endpoints")
    draw_guapi(axes[0, 2], pal_okabe,
               "A3. Guapi — Okabe–Ito (CVD-safe)")

    # ROW 2: dense edge-alpha variants
    draw_dense(axes[1, 0], edge_alpha=0.12, node_size=6,
               title="B1. Dense — edge α=0.12, node=6  (structure faint)")
    draw_dense(axes[1, 1], edge_alpha=0.06, node_size=4,
               title="B2. Dense — edge α=0.06, node=4  (nearly fog)")
    draw_dense(axes[1, 2], edge_alpha=0.18, node_size=8,
               title="B3. Dense — edge α=0.18, node=8  (more visible)")

    # ROW 3: cycles at three densities
    draw_cycles(axes[2, 0], density=0.22, edge_alpha=0.35,
                title="C1. Sparse graph (density 0.22) — cycles",
                seed=5)
    draw_cycles(axes[2, 1], density=0.32, edge_alpha=0.25,
                title="C2. Medium graph (density 0.32) — cycles",
                seed=5)
    draw_cycles(axes[2, 2], density=0.45, edge_alpha=0.15,
                title="C3. Dense graph (density 0.45) — cycles still legible",
                seed=5)

    plt.suptitle("Design mock-ups v2 — pick one cell per row "
                 "(A, B, C) to apply to real data",
                 fontsize=11, y=0.995)
    plt.tight_layout()
    plt.savefig("design_mockups_v2.png", dpi=150, bbox_inches='tight')
    plt.savefig("design_mockups_v2.pdf", bbox_inches='tight')
    print("wrote design_mockups_v2.{png,pdf}")


if __name__ == "__main__":
    main()
