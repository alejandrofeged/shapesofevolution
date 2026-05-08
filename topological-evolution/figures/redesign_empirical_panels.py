"""
Redesign all empirical shape panels with the approved v3 design:
  - dense 1-skeletons: edges drawn with alpha=0.12 (width 0.3), small nodes
  - any 1-skeleton with β₁ > 0: top-k diverse fundamental cycles overlaid
    in red / orange / gold
  - nodes still colored by resistance/group status but now use the warm
    palette (orange / blue / purple) where 3 categories apply

Originals have been backed up in figures/originals_before_redesign/.

Rebuilt panels (written with `_v2` suffix):
  - colombia_shape_panel_v2.{pdf,png}
  - cambodia_shape_panel_v2.{pdf,png}
  - arabidopsis_panel_v2.{pdf,png}
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import networkx as nx
from ripser import ripser
from sklearn.manifold import MDS

# ---------- paths ----------
OUT = "/sessions/affectionate-tender-faraday/mnt/outputs"
FIGS = ("/sessions/affectionate-tender-faraday/mnt/mapper-methods-paper/"
        "Claude-tda-mapper-genetics/figures")

# ---------- design palette ----------
PAL_WARM = ['#E67E22', '#2E86AB', '#8E44AD']     # orange / blue / purple
# Resistance palette — respects malaria-lit convention (red = resistant)
PAL_RES = ['#2b6cb0', '#9e9e9e', '#c53030']      # blue=S, grey=unknown, red=R
CYCLE_COLORS = ['#D62728', '#FF7F0E', '#FFC107']  # red / orange / gold

# index into a 3-colour palette: 0=Sensitive, 1=unknown, 2=Resistant
def _status_to_idx(vals):
    out = np.full(len(vals), 1, dtype=int)  # default = unknown
    for k, v in enumerate(vals):
        if isinstance(v, str):
            s = v.strip().lower()
            if s.startswith('sens'):
                out[k] = 0
            elif s.startswith('resist'):
                out[k] = 2
    return out


# ---------- topology helpers ----------
def compute_ph(D):
    D = np.asarray(D, dtype=np.float32)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    if np.isnan(D).any():
        D[np.isnan(D)] = np.nanmax(D)
    r = ripser(D, distance_matrix=True, maxdim=1)
    return r["dgms"], D


def choose_eps(h0, h1, D):
    h0f = h0[np.isfinite(h0[:, 1])]
    if len(h0f):
        eps = float(h0f[:, 1].max())
        if len(h1):
            eps = max(eps, float(np.percentile(h1[:, 0], 60)))
        return eps
    return float(np.percentile(D[np.triu_indices(len(D), 1)], 25))


def skeleton(D, eps):
    n = D.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    iu, ju = np.triu_indices(n, 1)
    mask = D[iu, ju] <= eps
    G.add_edges_from(list(zip(iu[mask].tolist(), ju[mask].tolist())))
    return G


def mds_layout(D, seed=7):
    m = MDS(n_components=2, dissimilarity="precomputed", random_state=seed,
            n_init=4, normalized_stress="auto")
    X = m.fit_transform(D)
    rng = np.random.RandomState(seed)
    span = max(float(np.ptp(X, axis=0).max()), 1e-6)
    X = X + rng.normal(0, span * 0.005, size=X.shape)
    return X


def spring_from_mds(G, mds_pos, seed=7, iters=200):
    if G.number_of_edges() == 0:
        return mds_pos
    init = {i: (float(mds_pos[i, 0]), float(mds_pos[i, 1]))
            for i in range(len(mds_pos))}
    lo = nx.spring_layout(G, pos=init, seed=seed, iterations=iters)
    return np.array([lo[i] for i in range(len(mds_pos))])


def fundamental_cycles(G):
    """Spanning-tree fundamental cycles."""
    cycles = []
    if G.number_of_edges() == 0:
        return cycles
    # Build a forest (handles disconnected components)
    components = list(nx.connected_components(G))
    for comp in components:
        subG = G.subgraph(comp).copy()
        if subG.number_of_edges() == 0:
            continue
        T = nx.minimum_spanning_tree(subG)
        for u, v in subG.edges():
            if not T.has_edge(u, v):
                try:
                    path = nx.shortest_path(T, u, v)
                    cycles.append(path + [u])
                except nx.NetworkXNoPath:
                    pass
    return cycles


def pick_diverse_cycles(cycles, k=3, jaccard_max=0.4):
    """Pick k long, mutually-distinct cycles."""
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


# ---------- rendering helpers ----------
def dense_style(G):
    """Decide edge alpha / width / node size from graph density."""
    E, V = G.number_of_edges(), max(G.number_of_nodes(), 1)
    ed = E / max(1, V * (V - 1) / 2)
    if E > 1500 or ed > 0.2:
        return dict(edge_alpha=0.10, edge_w=0.25, node_s=10, edge_c='0.25')
    if E > 500 or ed > 0.08:
        return dict(edge_alpha=0.18, edge_w=0.35, node_s=18, edge_c='0.35')
    return dict(edge_alpha=0.45, edge_w=0.55, node_s=30, edge_c='#777')


def plot_skeleton(ax, D, pos, h0, h1, color_idx, title, palette=None):
    if palette is None:
        palette = PAL_WARM
    eps = choose_eps(h0, h1, D)
    G = skeleton(D, eps)
    pos = spring_from_mds(G, pos)
    st = dense_style(G)

    # draw edges
    for (i, j) in G.edges():
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                color=st['edge_c'], alpha=st['edge_alpha'],
                linewidth=st['edge_w'], zorder=1)

    # nodes (colour by category index, using the supplied 3-colour palette)
    colors = [palette[c] for c in color_idx]
    ax.scatter(pos[:, 0], pos[:, 1], c=colors,
               s=st['node_s'], edgecolor='white', linewidths=0.6, zorder=2,
               alpha=0.92)

    # overlay top-3 diverse fundamental cycles
    cycs = pick_diverse_cycles(fundamental_cycles(G), k=3, jaccard_max=0.45)
    for i, cyc in enumerate(cycs):
        xs = [pos[v, 0] for v in cyc]
        ys = [pos[v, 1] for v in cyc]
        ax.plot(xs, ys, color=CYCLE_COLORS[i], linewidth=2.2,
                alpha=0.95, zorder=3, solid_capstyle='round')
        ax.scatter([pos[v, 0] for v in cyc[:-1]],
                   [pos[v, 1] for v in cyc[:-1]],
                   s=max(30, st['node_s'] * 1.5),
                   facecolor=CYCLE_COLORS[i],
                   edgecolor='white', linewidths=0.5, zorder=4,
                   alpha=0.95)

    ax.set_title(title, fontsize=10, loc='left')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ['top', 'right', 'bottom', 'left']:
        ax.spines[s].set_visible(False)
    ax.text(0.02, 0.02,
            f"ε={eps:.4f}\n|V|={G.number_of_nodes()}  "
            f"|E|={G.number_of_edges()}\nβ₁={len(h1)}",
            transform=ax.transAxes, fontsize=7.5, color='#444',
            va='bottom', ha='left',
            bbox=dict(boxstyle='round,pad=0.25',
                      fc='white', ec='none', alpha=0.85))
    return eps, G


def plot_pd(ax, dgms, title):
    h0, h1 = dgms[0], dgms[1]
    h0f = h0[np.isfinite(h0[:, 1])]
    max_val = 0.0
    if len(h0f):
        max_val = max(max_val, h0f[:, 1].max())
    if len(h1):
        max_val = max(max_val, h1[:, 1].max())
    if max_val == 0:
        max_val = 1.0
    lim = max_val * 1.08
    ax.plot([0, lim], [0, lim], color='#888', linestyle='--',
            linewidth=0.8, alpha=0.6)
    if len(h0f):
        ax.scatter(h0f[:, 0], h0f[:, 1], c='#2b6cb0', s=14, alpha=0.5,
                   edgecolor='none', label=f'$H_0$ ({len(h0)})')
    if len(h1):
        ax.scatter(h1[:, 0], h1[:, 1], c='#c53030', s=22, alpha=0.85,
                   edgecolor='white', linewidth=0.4,
                   label=f'$H_1$ ({len(h1)})')
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel('birth'); ax.set_ylabel('death')
    ax.set_title(title, fontsize=10, loc='left')
    ax.legend(loc='lower right', fontsize=8, frameon=False)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.2)


def plot_barcode(ax, dgms, title, top_n=25):
    h1 = dgms[1]
    if len(h1) == 0:
        ax.text(0.5, 0.5, 'no H$_1$ cycles', ha='center', va='center',
                transform=ax.transAxes, fontsize=9, color='#888')
        ax.set_title(title, fontsize=10, loc='left')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ['top', 'right', 'left']:
            ax.spines[s].set_visible(False)
        return
    persistence = h1[:, 1] - h1[:, 0]
    order = np.argsort(-persistence)[:top_n]
    for k, idx in enumerate(order):
        ax.plot([h1[idx, 0], h1[idx, 1]], [k, k], color='#c53030',
                linewidth=1.5, alpha=0.9, solid_capstyle='butt')
    ax.set_xlabel('filtration')
    ax.set_ylabel('cycle rank\n(by persistence)', fontsize=9)
    ax.set_title(title, fontsize=10, loc='left')
    ax.invert_yaxis()
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(axis='x', alpha=0.2)


# ======================================================================
# Colombia Cauca shape panels
# ======================================================================
def rebuild_colombia():
    print('=== Colombia Cauca shape panels ===')
    D_col = np.load(f'{OUT}/colombia_distance.npy')
    meta_col = pd.read_csv(f'{OUT}/colombia_metadata.csv')
    sulf = meta_col['Sulfadoxine'].values
    pyr = meta_col['Pyrimethamine'].values
    mask_all = np.arange(len(meta_col))
    mask_SPR = np.where((sulf == 'Resistant') & (pyr == 'Resistant'))[0]
    mask_SPS = np.where((sulf == 'Sensitive') & (pyr == 'Sensitive'))[0]

    subsets = [('all', mask_all, f'A. All Cauca (n={len(mask_all)})'),
               ('SP-R', mask_SPR, f'B. Sulf-R ∧ Pyr-R (n={len(mask_SPR)})'),
               ('SP-S', mask_SPS, f'C. Sulf-S ∧ Pyr-S (n={len(mask_SPS)})')]

    fig = plt.figure(figsize=(13.5, 10.5))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.3, 1, 1],
                          left=0.04, right=0.99, top=0.90, bottom=0.05,
                          hspace=0.32, wspace=0.22)

    for row, (key, idx, panel_title) in enumerate(subsets):
        D_sub = D_col[idx][:, idx]
        dgms, D_sub = compute_ph(D_sub)
        pos = mds_layout(D_sub)
        color_idx = _status_to_idx(sulf[idx])

        ax_sk = fig.add_subplot(gs[row, 0])
        eps, G = plot_skeleton(ax_sk, D_sub, pos, dgms[0], dgms[1],
                               color_idx,
                               f'{panel_title} — 1-skeleton at ε',
                               palette=PAL_RES)
        ax_pd = fig.add_subplot(gs[row, 1])
        plot_pd(ax_pd, dgms, 'persistence diagram')
        ax_bc = fig.add_subplot(gs[row, 2])
        plot_barcode(ax_bc, dgms, '$H_1$ barcode (top 25)')
        print(f'  {key}: β0={len(dgms[0])} β1={len(dgms[1])} '
              f'eps={eps:.4f} |E|={G.number_of_edges()}')

    handles = [Patch(color=PAL_RES[0], label='Sulfadoxine-S'),
               Patch(color=PAL_RES[1], label='unknown'),
               Patch(color=PAL_RES[2], label='Sulfadoxine-R')]
    handles += [Patch(color=c, label=f'cycle {i+1}')
                for i, c in enumerate(CYCLE_COLORS)]
    fig.legend(handles=handles, loc='upper right', ncol=6, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.99, 0.97))
    fig.text(0.02, 0.965,
             'Colombia Cauca — topology of SP resistance: '
             r'SP-R carries $\beta_1$ cycles across multiple backgrounds '
             r'(K$_4$); SP-S is near-clonal (K$_1$)',
             fontsize=11, ha='left', va='center')
    fig.savefig(f'{FIGS}/colombia_shape_panel_v2.pdf', bbox_inches='tight')
    fig.savefig(f'{FIGS}/colombia_shape_panel_v2.png',
                dpi=180, bbox_inches='tight')
    print(f'  wrote {FIGS}/colombia_shape_panel_v2.png')
    plt.close(fig)


# ======================================================================
# Cambodia shape panels
# ======================================================================
def rebuild_cambodia():
    print('\n=== Cambodia shape panels ===')
    BASE = f'{OUT}/pf7_data'
    D_full = np.load('/sessions/affectionate-tender-faraday/mnt/uploads/'
                     'Pf7_genetic_distance_matrix.npy', mmap_mode='r')
    meta_full = pd.read_csv(f'{BASE}/Pf7_samples.txt', sep='\t')
    res = pd.read_csv(
        f'{BASE}/Pf7_inferred_resistance_status_classification.txt', sep='\t')
    df = meta_full.merge(res, on='Sample', how='left')
    kh = df[(df['Country'] == 'Cambodia') & (df['QC pass'] == True)].copy()
    kh['Year'] = kh['Year'].astype('Int64')
    kh['_ix'] = kh.index.to_numpy()

    SUBSAMPLE = 100
    SEED = 7

    def subs(years):
        sub = kh[kh['Year'].isin(years)]
        idx = sub['_ix'].to_numpy()
        rng = np.random.RandomState(SEED)
        n = min(SUBSAMPLE, len(idx))
        chosen = rng.choice(idx, n, replace=False); chosen.sort()
        Dsub = np.array(D_full[chosen][:, chosen], dtype=np.float32)
        art = df.loc[chosen, 'Artemisinin'].values
        year = df.loc[chosen, 'Year'].astype(int).values
        return Dsub, art, year, chosen

    phases = [
        ('mid-sweep', [2010, 2011], 'A. Mid-sweep (2010–11)'),
        ('fixation', [2017, 2018], 'B. Fixation (2017–18)'),
    ]

    fig = plt.figure(figsize=(13.5, 8.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1],
                          left=0.04, right=0.99, top=0.89, bottom=0.07,
                          hspace=0.30, wspace=0.22)

    for row, (key, years, panel_title) in enumerate(phases):
        D_sub, art, year, chosen = subs(years)
        dgms, D_sub = compute_ph(D_sub)
        pos = mds_layout(D_sub)
        color_idx = _status_to_idx(art)

        ax_sk = fig.add_subplot(gs[row, 0])
        eps, G = plot_skeleton(ax_sk, D_sub, pos, dgms[0], dgms[1],
                               color_idx, f'{panel_title} — 1-skeleton',
                               palette=PAL_RES)
        ax_pd = fig.add_subplot(gs[row, 1])
        plot_pd(ax_pd, dgms, 'persistence diagram')
        ax_bc = fig.add_subplot(gs[row, 2])
        plot_barcode(ax_bc, dgms, '$H_1$ barcode (top 25)')
        n_R = int((np.asarray(art) == 'Resistant').sum())
        n_S = int((np.asarray(art) == 'Sensitive').sum())
        print(f'  {key}: n={len(chosen)} art-R={n_R} art-S={n_S} '
              f'β0={len(dgms[0])} β1={len(dgms[1])} eps={eps:.4f} '
              f'|E|={G.number_of_edges()}')

    handles = [Patch(color=PAL_RES[0], label='Artemisinin-S'),
               Patch(color=PAL_RES[1], label='unknown'),
               Patch(color=PAL_RES[2], label='Artemisinin-R')]
    handles += [Patch(color=c, label=f'cycle {i+1}')
                for i, c in enumerate(CYCLE_COLORS)]
    fig.legend(handles=handles, loc='upper right', ncol=6, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.99, 0.96))
    fig.text(0.02, 0.955,
             'Cambodia artemisinin sweep — shape at mid-sweep vs fixation '
             r'(K$_5$ transient: bridges at mid-sweep, collapse toward '
             'clonal at fixation)',
             fontsize=11, ha='left', va='center')
    fig.savefig(f'{FIGS}/cambodia_shape_panel_v2.pdf', bbox_inches='tight')
    fig.savefig(f'{FIGS}/cambodia_shape_panel_v2.png',
                dpi=180, bbox_inches='tight')
    print(f'  wrote {FIGS}/cambodia_shape_panel_v2.png')
    plt.close(fig)


# ======================================================================
# Arabidopsis panel
# ======================================================================
def rebuild_arabidopsis():
    print('\n=== Arabidopsis panel ===')
    with open(f'{OUT}/arabidopsis_ph_full.json') as f:
        ph = json.load(f)
    meta = pd.read_csv(f'{OUT}/arabidopsis_metadata.csv')
    D = np.load(f'{OUT}/arabidopsis_distance.npy').astype(np.float32)

    by_country = ph['by_country']
    rows = []
    for c, r in by_country.items():
        if r['n'] >= 8:
            rows.append({'country': c, 'n': r['n'], 'beta1': r['beta1'],
                         'Pi1': r['Pi1_sum_lifetime'],
                         'mean_d': r['mean_distance'],
                         'b1_per_n': r['beta1'] / r['n']})
    dfc = pd.DataFrame(rows).sort_values('b1_per_n', ascending=False)

    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1.1, 1.0],
                          left=0.05, right=0.99, top=0.90, bottom=0.07,
                          hspace=0.45, wspace=0.28)

    # --- A: per-country bars ---
    axA = fig.add_subplot(gs[0, :])
    order = dfc.sort_values('b1_per_n')
    # warm palette highlights for relict / expansion
    colors = []
    for c in order['country']:
        if c == 'Spain':
            colors.append(PAL_WARM[2])         # purple - relict
        elif c == 'Sweden':
            colors.append(PAL_WARM[1])         # blue - mid
        elif c == 'United Kingdom':
            colors.append(PAL_WARM[0])         # orange - expansion
        else:
            colors.append('#999')              # grey
    axA.bar(range(len(order)), order['b1_per_n'], color=colors,
            edgecolor='white', linewidth=0.6)
    for i, (c, n, b1, pi1) in enumerate(zip(order['country'], order['n'],
                                            order['beta1'], order['Pi1'])):
        axA.text(i, order['b1_per_n'].iloc[i] + 0.02,
                 f'β₁={b1}\nn={n}', ha='center', fontsize=8, color='#444')
    axA.set_xticks(range(len(order)))
    axA.set_xticklabels(order['country'], rotation=18, ha='right', fontsize=9)
    axA.set_ylabel(r'$\beta_1 / n$ (cycle density)')
    axA.set_title(
        'A. Arabidopsis 1001 Genomes — per-country cycle density '
        r'(Iberian relict: Spain $\gg$ Sweden; expansion zones near-null)',
        fontsize=11, loc='left')
    for s in ['top', 'right']:
        axA.spines[s].set_visible(False)
    axA.grid(axis='y', alpha=0.2)

    # --- per-country shape panels (dummy color_idx: all samples "unknown") ---
    def subset(country):
        mask = meta['country'].values == country
        idx = np.where(mask)[0]
        Dsub = D[idx][:, idx]
        dgms, Dsub = compute_ph(Dsub)
        return dgms, Dsub, idx

    dgms_spain, D_spain, idx_spain = subset('Spain')
    dgms_uk, D_uk, idx_uk = subset('United Kingdom')
    dgms_se, D_se, idx_se = subset('Sweden')
    print(f'  Spain n={len(idx_spain)}  β1={len(dgms_spain[1])}')
    print(f'  UK    n={len(idx_uk)}     β1={len(dgms_uk[1])}')
    print(f'  SE    n={len(idx_se)}     β1={len(dgms_se[1])}')

    # Use country-anchor colour as single node colour (override _status_to_idx)
    def plot_country(ax, D_, dgms_, n, lbl, pal_idx):
        pos = mds_layout(D_)
        eps = choose_eps(dgms_[0], dgms_[1], D_)
        G = skeleton(D_, eps)
        pos = spring_from_mds(G, pos)
        st = dense_style(G)
        for (i, j) in G.edges():
            ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                    color=st['edge_c'], alpha=st['edge_alpha'],
                    linewidth=st['edge_w'], zorder=1)
        ax.scatter(pos[:, 0], pos[:, 1],
                   c=PAL_WARM[pal_idx],
                   s=st['node_s'], edgecolor='white', linewidths=0.6,
                   zorder=2, alpha=0.92)
        cycs = pick_diverse_cycles(fundamental_cycles(G), k=3,
                                   jaccard_max=0.45)
        for k, cyc in enumerate(cycs):
            xs = [pos[v, 0] for v in cyc]
            ys = [pos[v, 1] for v in cyc]
            ax.plot(xs, ys, color=CYCLE_COLORS[k], linewidth=2.2,
                    alpha=0.95, zorder=3, solid_capstyle='round')
            ax.scatter([pos[v, 0] for v in cyc[:-1]],
                       [pos[v, 1] for v in cyc[:-1]],
                       s=max(30, st['node_s'] * 1.5),
                       facecolor=CYCLE_COLORS[k],
                       edgecolor='white', linewidths=0.5, zorder=4,
                       alpha=0.95)
        ax.set_title(lbl, fontsize=10, loc='left')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ['top', 'right', 'bottom', 'left']:
            ax.spines[s].set_visible(False)
        ax.text(0.02, 0.02,
                f"ε={eps:.3f}\n|V|={G.number_of_nodes()}  "
                f"|E|={G.number_of_edges()}\nβ₁={len(dgms_[1])}",
                transform=ax.transAxes, fontsize=7.5, color='#444',
                va='bottom', ha='left',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none',
                          alpha=0.85))

    axB = fig.add_subplot(gs[1, 0])
    plot_country(axB, D_spain, dgms_spain, len(idx_spain),
                 f'B. Spain (Iberian relict, n={len(idx_spain)}) — 1-skeleton',
                 pal_idx=2)
    axC = fig.add_subplot(gs[1, 1])
    plot_pd(axC, dgms_spain,
            f'C. Spain — persistence diagram ($\\beta_1={len(dgms_spain[1])}$)')
    axD = fig.add_subplot(gs[1, 2])
    plot_country(axD, D_uk, dgms_uk, len(idx_uk),
                 f'D. United Kingdom (expansion, n={len(idx_uk)}) — 1-skeleton',
                 pal_idx=0)
    axE = fig.add_subplot(gs[2, 0])
    plot_pd(axE, dgms_uk,
            f'E. UK — persistence diagram ($\\beta_1={len(dgms_uk[1])}$)')
    axF = fig.add_subplot(gs[2, 1])
    plot_country(axF, D_se, dgms_se, len(idx_se),
                 f'F. Sweden (post-glacial expansion, n={len(idx_se)}) — 1-skeleton',
                 pal_idx=1)
    axG = fig.add_subplot(gs[2, 2])
    plot_pd(axG, dgms_se,
            f'G. Sweden — persistence diagram ($\\beta_1={len(dgms_se[1])}$)')

    fig.text(0.03, 0.965,
             'Arabidopsis thaliana — A-alphabet empirical test: '
             r'Iberian relict populations carry dense H$_1$ structure (A$_2$); '
             'post-glacial expansion populations trend toward near-null topology',
             fontsize=11.5, ha='left')

    fig.savefig(f'{FIGS}/arabidopsis_panel_v2.pdf', bbox_inches='tight')
    fig.savefig(f'{FIGS}/arabidopsis_panel_v2.png',
                dpi=180, bbox_inches='tight')
    print(f'  wrote {FIGS}/arabidopsis_panel_v2.png')
    plt.close(fig)


if __name__ == '__main__':
    rebuild_colombia()
    rebuild_cambodia()
    rebuild_arabidopsis()
    print('\nall done.')
