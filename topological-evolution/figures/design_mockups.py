"""
Design mockups for three visual changes requested by AFR:
(a) Guapi Mapper 1-skeleton recoloured to 3 STRUCTURE groups (not 5).
(b) Dense (SEA-like) 1-skeleton with no node size and transparent edges.
(c) Highlighted-cycle overlay applied to another complex shape
    (analogous to cycle_overlay.pdf but on the Colombia-style graph).

Uses synthetic graphs matching the reported n and |E| so the design
can be judged before re-running on real data (which lives on the
other workstation).
"""
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Patch

rng = np.random.default_rng(7)

# -----------------------------------------------------------------------
# Panel A : Guapi Mapper 1-skeleton, 3 groups (was 5)
# Guapi reported: nodes=54, edges=30, V=100, H0=1, H1=0, H1(PH)=3147
# Shape: predominantly tree-like path with a few side branches.
# -----------------------------------------------------------------------
def build_guapi_mapper():
    n = 54
    # Build a tree-ish skeleton with one main spine and a few side branches
    G = nx.Graph()
    G.add_nodes_from(range(n))
    # spine: 0-1-2-...-35 with small offsets
    for i in range(35):
        G.add_edge(i, i+1)
    # side-branches at various spine positions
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
            if rng.random() < 0.35:
                prev = k
    return G


def panel_guapi_three_groups(ax):
    G = build_guapi_mapper()
    pos = nx.kamada_kawai_layout(G)
    # assign three groups by spine-position (left / middle / right)
    xs = np.array([pos[v][0] for v in G.nodes()])
    q1, q2 = np.quantile(xs, [1/3, 2/3])
    group = {v: (0 if pos[v][0] < q1 else 1 if pos[v][0] < q2 else 2)
             for v in G.nodes()}
    # sizes proportional to a fake "point count"
    sizes = rng.integers(6, 40, size=len(G))
    colors3 = ['#E67E22', '#2E86AB', '#8E44AD']  # orange, blue, purple
    node_colors = [colors3[group[v]] for v in G.nodes()]

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#888', width=0.9,
                           alpha=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_size=sizes*4,
                           node_color=node_colors,
                           edgecolors='white', linewidths=0.6)

    ax.set_title("A. Guapi Mapper 1-skeleton — 3 STRUCTURE groups",
                 fontsize=10, loc='left')
    ax.text(0.01, 0.97, "nodes=54, edges=30\n|V|=100  β₀=1  β₁=0\nΠ₁(PH)=3,147",
            transform=ax.transAxes, fontsize=7,
            va='top', bbox=dict(facecolor='white', edgecolor='0.8', pad=2))
    legend = [Patch(facecolor=c, label=f'Group {i+1}') for i, c in enumerate(colors3)]
    ax.legend(handles=legend, loc='lower right', fontsize=8, frameon=False)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# -----------------------------------------------------------------------
# Panel B : dense SEA-like graph — no node size, transparent edges
# Cambodia/SEA reported: V=100, edges ≈ 2000–4000
# -----------------------------------------------------------------------
def build_dense_graph(n=100, m=2400, seed=11):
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


def panel_dense_no_nodesize(ax):
    G = build_dense_graph(n=100, m=2000, seed=11)
    pos = nx.spring_layout(G, seed=4, k=0.08, iterations=120)
    # transparent edges
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='0.25',
                           width=0.25, alpha=0.08)
    # nearly invisible nodes (tiny, transparent)
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_size=5, node_color='#D32F2F',
                           alpha=0.55, linewidths=0)
    ax.set_title("B. Dense SEA-style graph — transparent edges, minimal nodes",
                 fontsize=10, loc='left')
    ax.text(0.01, 0.97,
            "|V|=100  |E|≈2000\nno node size, edge α=0.08",
            transform=ax.transAxes, fontsize=7, va='top',
            bbox=dict(facecolor='white', edgecolor='0.8', pad=2))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# -----------------------------------------------------------------------
# Panel C : highlighted-cycle overlay on another shape
# (Colombia-Cauca-style: moderately dense, β₁=12)
# Show three longest fundamental cycles in red / orange / gold.
# -----------------------------------------------------------------------
def build_colombia_like():
    # build a graph known to have β₁ > 1 by construction
    n = 62
    G = nx.random_geometric_graph(n, 0.28, seed=5)
    # add a few extra long-range edges to create distinct cycles
    extras = [(2, 40), (7, 55), (12, 49), (18, 58),
              (25, 46), (31, 52), (5, 38)]
    for a, b in extras:
        if a < n and b < n:
            G.add_edge(a, b)
    return G


def find_long_cycles(G, k=3):
    """Return the k longest fundamental cycles of G (spanning-tree cycle basis)."""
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


def panel_highlighted_cycles(ax):
    G = build_colombia_like()
    pos = nx.spring_layout(G, seed=12, k=0.25, iterations=100)
    # background graph: faint edges, tiny nodes
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='0.4',
                           width=0.4, alpha=0.25)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=14,
                           node_color='#1F77B4', alpha=0.55, linewidths=0)

    cycles = find_long_cycles(G, k=3)
    cycle_colors = ['#D62728', '#FF7F0E', '#FFC107']  # red, orange, gold
    for i, cyc in enumerate(cycles):
        edges = list(zip(cyc[:-1], cyc[1:]))
        nx.draw_networkx_edges(G, pos, ax=ax,
                               edgelist=edges,
                               edge_color=cycle_colors[i],
                               width=2.6, alpha=0.95)
        # mark the cycle vertices slightly larger
        nx.draw_networkx_nodes(G, pos, ax=ax,
                               nodelist=cyc[:-1],
                               node_size=36,
                               node_color=cycle_colors[i],
                               edgecolors='white', linewidths=0.5,
                               alpha=0.95)
    ax.set_title("C. Highlighted fundamental cycles on a Colombia-style graph",
                 fontsize=10, loc='left')
    ax.text(0.01, 0.97,
            "|V|=62, β₁=12\nredundant edges → longest 3 cycles\nhighlighted in red / orange / gold",
            transform=ax.transAxes, fontsize=7, va='top',
            bbox=dict(facecolor='white', edgecolor='0.8', pad=2))
    legend = [Patch(facecolor=cycle_colors[i],
                    label=f'cycle {i+1}  length={len(cycles[i])-1}')
              for i in range(len(cycles))]
    ax.legend(handles=legend, loc='lower right', fontsize=8, frameon=False)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    panel_guapi_three_groups(axes[0])
    panel_dense_no_nodesize(axes[1])
    panel_highlighted_cycles(axes[2])
    plt.suptitle("Design mockups — three visual proposals "
                 "(synthetic graphs matching reported n/|E|)",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    out_png = "design_mockups.png"
    out_pdf = "design_mockups.pdf"
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.savefig(out_pdf, bbox_inches='tight')
    print(f"wrote {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
