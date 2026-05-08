#!/usr/bin/env python3
"""
Coalescent simulations for the topological evolution paper.
Pure-Python implementation (no msprime/GSL dependency).

Implements a Hudson-style coalescent with:
  - Optional population split (2-deme island model)
  - Optional recombination (ancestral recombination graph via Hudson 1983)
  - Optional symmetric migration

Generates Hamming distance matrices, computes persistent homology (Ripser),
extracts graph features, and trains a Random Forest classifier.

50 replicates × 50 samples × 4 models.
"""

import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import json
import time

np.random.seed(42)

# ============ PARAMETERS ============
N_REPS = 50
N_SAMPLES = 50
SEQ_LENGTH = 5000  # number of independent sites
MU = 1e-3          # mutation prob per site per generation (on the coalescent timescale this sets density)

MODELS = {
    'clonal':      dict(recombination_rate=0,    migration_rate=0,     split=False),
    'divergence':  dict(recombination_rate=0,    migration_rate=0,     split=True),
    'low_recomb':  dict(recombination_rate=5e-4, migration_rate=0.002, split=True),
    'high_recomb': dict(recombination_rate=5e-2, migration_rate=0.02,  split=True),
}


# ============ COALESCENT SIMULATOR ============

def _coalesce_single_pop(n, Ne=1000, rng=None):
    """
    Simple Kingman coalescent for n samples in a single population of size Ne.
    Returns a tree as (parent, branch_length) arrays and total tree height.
    """
    if rng is None:
        rng = np.random.default_rng()

    # nodes: 0..n-1 are leaves, n.. are internal
    n_nodes = 2*n - 1
    parent = np.full(n_nodes, -1, dtype=int)
    branch_len = np.zeros(n_nodes)

    active = list(range(n))
    t = 0.0
    next_node = n

    while len(active) > 1:
        k = len(active)
        rate = k * (k - 1) / (2.0 * 2 * Ne)  # coalescent rate
        dt = rng.exponential(1.0 / rate)
        t += dt

        # pick two to coalesce
        i, j = rng.choice(len(active), 2, replace=False)
        c1, c2 = active[i], active[j]

        parent[c1] = next_node
        parent[c2] = next_node
        branch_len[c1] = dt if parent[c1] == next_node else t
        branch_len[c2] = dt if parent[c2] == next_node else t

        # remove the two, add the new
        active = [a for idx, a in enumerate(active) if idx != i and idx != j]
        active.append(next_node)
        next_node += 1

    return parent, t


def simulate_genotypes_clonal(n_samples, seq_length, mu, Ne=1000, rng=None):
    """
    Simulate genotypes under a clonal (no recombination) model.
    Each site has an independent gene tree (but all are the same tree for clonal).
    We simulate one tree and drop mutations along branches.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = n_samples
    n_nodes = 2*n - 1

    # Build coalescent tree
    children = [[] for _ in range(n_nodes)]
    parent = np.full(n_nodes, -1, dtype=int)
    node_time = np.zeros(n_nodes)

    active = list(range(n))
    t = 0.0
    next_node = n

    while len(active) > 1:
        k = len(active)
        rate = k * (k - 1) / (2.0 * 2 * Ne)
        dt = rng.exponential(1.0 / rate)
        t += dt

        i, j = rng.choice(len(active), 2, replace=False)
        c1, c2 = active[i], active[j]

        parent[c1] = next_node
        parent[c2] = next_node
        children[next_node] = [c1, c2]
        node_time[next_node] = t

        active = [a for idx, a in enumerate(active) if idx != i and idx != j]
        active.append(next_node)
        next_node += 1

    root = active[0]

    # Drop mutations: for each site, traverse the tree, each branch gets Poisson(mu * branch_length) mutations
    genotypes = np.zeros((n, seq_length), dtype=np.int8)

    for site in range(seq_length):
        # Traverse tree top-down, accumulate mutations
        state = np.zeros(n_nodes, dtype=np.int8)
        stack = [root]
        while stack:
            nd = stack.pop()
            for ch in children[nd]:
                bl = node_time[nd] - node_time[ch]
                n_mut = rng.poisson(mu * bl)
                state[ch] = (state[nd] + n_mut) % 2  # binary allele
                stack.append(ch)
        genotypes[:, site] = state[:n]

    return genotypes


def simulate_genotypes_split(n_samples, seq_length, mu, Ne=500, split_time=500,
                              recombination_rate=0, migration_rate=0, rng=None):
    """
    Simulate genotypes under a 2-population split model with optional
    migration and recombination.

    For recombination: we treat each site as having an independent gene tree
    drawn from the structured coalescent (with migration). This approximates
    the effect of recombination breaking up linkage.

    With recombination_rate=0, all sites share the same tree.
    With recombination_rate>0, sites are grouped into blocks whose boundaries
    are determined by recombination breakpoints, each block gets an independent tree.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = n_samples
    n_per_pop = n // 2

    # Determine recombination breakpoints (number of independent trees)
    # Expected number of recombination events across the genome
    n_breakpoints = rng.poisson(recombination_rate * seq_length * 4 * Ne)
    n_breakpoints = min(n_breakpoints, seq_length - 1)

    if n_breakpoints > 0:
        breakpoints = sorted(rng.choice(seq_length - 1, size=n_breakpoints, replace=False) + 1)
        block_starts = [0] + list(breakpoints)
        block_ends = list(breakpoints) + [seq_length]
    else:
        block_starts = [0]
        block_ends = [seq_length]

    genotypes = np.zeros((n, seq_length), dtype=np.int8)

    for bs, be in zip(block_starts, block_ends):
        block_len = be - bs

        # Simulate structured coalescent for this block
        tree_genotypes = _simulate_structured_tree_and_mutate(
            n_per_pop, Ne, split_time, migration_rate, mu, block_len, rng
        )
        genotypes[:, bs:be] = tree_genotypes

    return genotypes


def _simulate_structured_tree_and_mutate(n_per_pop, Ne, split_time, migration_rate,
                                          mu, n_sites, rng):
    """
    Simulate a structured coalescent (2 pops, split at split_time, optional migration)
    and drop mutations.
    """
    n = 2 * n_per_pop
    n_nodes = 2 * n - 1

    children = [[] for _ in range(n_nodes)]
    parent = np.full(n_nodes, -1, dtype=int)
    node_time = np.zeros(n_nodes)

    # lineages: (node_id, population)
    # pop 0: samples 0..n_per_pop-1, pop 1: samples n_per_pop..n-1
    active = [(i, 0) for i in range(n_per_pop)] + [(i, 1) for i in range(n_per_pop, n)]
    t = 0.0
    next_node = n
    merged = False  # have we passed split_time?

    while len(active) > 1:
        # Count lineages per pop
        if not merged:
            pops = {0: [], 1: []}
            for node_id, pop in active:
                pops[pop].append(node_id)
            k0, k1 = len(pops[0]), len(pops[1])

            # Rates
            coal_rate_0 = k0 * (k0 - 1) / (2.0 * 2 * Ne) if k0 >= 2 else 0
            coal_rate_1 = k1 * (k1 - 1) / (2.0 * 2 * Ne) if k1 >= 2 else 0
            mig_rate = migration_rate * (k0 + k1) if migration_rate > 0 else 0
            total_rate = coal_rate_0 + coal_rate_1 + mig_rate

            if total_rate == 0:
                # Jump to split time
                t = split_time
                merged = True
                active = [(nid, 0) for nid, _ in active]
                continue

            dt = rng.exponential(1.0 / total_rate)

            if t + dt >= split_time and not merged:
                # Jump to split time, merge populations
                t = split_time
                merged = True
                active = [(nid, 0) for nid, _ in active]
                continue

            t += dt

            # Determine event
            u = rng.random() * total_rate
            if u < coal_rate_0 and k0 >= 2:
                # Coalescence in pop 0
                idx = rng.choice(k0, 2, replace=False)
                c1, c2 = pops[0][idx[0]], pops[0][idx[1]]
                parent[c1] = next_node
                parent[c2] = next_node
                children[next_node] = [c1, c2]
                node_time[next_node] = t
                active = [(nid, p) for nid, p in active if nid != c1 and nid != c2]
                active.append((next_node, 0))
                next_node += 1
            elif u < coal_rate_0 + coal_rate_1 and k1 >= 2:
                # Coalescence in pop 1
                idx = rng.choice(k1, 2, replace=False)
                c1, c2 = pops[1][idx[0]], pops[1][idx[1]]
                parent[c1] = next_node
                parent[c2] = next_node
                children[next_node] = [c1, c2]
                node_time[next_node] = t
                active = [(nid, p) for nid, p in active if nid != c1 and nid != c2]
                active.append((next_node, 1))
                next_node += 1
            else:
                # Migration event: move a random lineage to the other pop
                all_nodes = [(nid, p) for nid, p in active]
                migrant_idx = rng.integers(len(all_nodes))
                nid, p = all_nodes[migrant_idx]
                new_p = 1 - p
                active[migrant_idx] = (nid, new_p)
        else:
            # After merge: single-population coalescent with Ne_anc = 2*Ne
            Ne_anc = 2 * Ne
            k = len(active)
            rate = k * (k - 1) / (2.0 * 2 * Ne_anc)
            if rate == 0:
                break
            dt = rng.exponential(1.0 / rate)
            t += dt

            idx = rng.choice(k, 2, replace=False)
            c1 = active[idx[0]][0]
            c2 = active[idx[1]][0]

            parent[c1] = next_node
            parent[c2] = next_node
            children[next_node] = [c1, c2]
            node_time[next_node] = t

            active = [a for i, a in enumerate(active) if i != idx[0] and i != idx[1]]
            active.append((next_node, 0))
            next_node += 1

    root = active[0][0]

    # Drop mutations
    genotypes = np.zeros((n, n_sites), dtype=np.int8)
    for site in range(n_sites):
        state = np.zeros(n_nodes, dtype=np.int8)
        stack = [root]
        while stack:
            nd = stack.pop()
            for ch in children[nd]:
                bl = node_time[nd] - node_time[ch]
                n_mut = rng.poisson(mu * bl)
                state[ch] = (state[nd] + n_mut) % 2
                stack.append(ch)
        genotypes[:, site] = state[:n]

    return genotypes


def simulate(model_name, cfg, rep):
    """Run one simulation and return Hamming distance matrix."""
    rng = np.random.default_rng(seed=rep * 1000 + hash(model_name) % 10000)

    if not cfg['split']:
        G = simulate_genotypes_clonal(N_SAMPLES, SEQ_LENGTH, MU, Ne=1000, rng=rng)
    else:
        G = simulate_genotypes_split(
            N_SAMPLES, SEQ_LENGTH, MU, Ne=500, split_time=500,
            recombination_rate=cfg['recombination_rate'],
            migration_rate=cfg['migration_rate'],
            rng=rng
        )

    if G.shape[1] == 0:
        return np.zeros((G.shape[0], G.shape[0]))
    return squareform(pdist(G, 'hamming'))


# ============ FEATURE EXTRACTION ============

def graph_features(D, percentile=15):
    """Extract graph-theoretic features from threshold graph."""
    n = D.shape[0]
    nz = D[D > 0]
    if len(nz) == 0:
        return dict(n_components=1, cycle_rank=0, mean_degree=0, max_degree=0,
                     clustering_coeff=0, diameter=0)

    th = np.percentile(nz, percentile)
    A = ((D > 0) & (D <= th)).astype(int)
    np.fill_diagonal(A, 0)

    deg = A.sum(axis=1)
    n_edges = A.sum() // 2

    # Components via BFS
    visited = set(); n_comp = 0
    for s in range(n):
        if s not in visited:
            n_comp += 1; stack = [s]
            while stack:
                nd = stack.pop()
                if nd not in visited:
                    visited.add(nd)
                    stack.extend(np.where(A[nd] > 0)[0].tolist())

    cycle_rank = n_edges - n + n_comp

    # Clustering coefficient
    cc_vals = []
    for i in range(n):
        neighbors = np.where(A[i] > 0)[0]
        k = len(neighbors)
        if k < 2: continue
        links = sum(A[ni, nj] for idx, ni in enumerate(neighbors) for nj in neighbors[idx+1:])
        cc_vals.append(2 * links / (k * (k - 1)))
    clustering = np.mean(cc_vals) if cc_vals else 0

    # Diameter (approx via BFS from 5 random nodes)
    def bfs_dist(start):
        dist = {start: 0}; queue = [start]
        while queue:
            node = queue.pop(0)
            for nb in np.where(A[node] > 0)[0]:
                if nb not in dist: dist[nb] = dist[node] + 1; queue.append(nb)
        return max(dist.values()) if dist else 0
    diam = max(bfs_dist(i) for i in np.random.choice(n, min(5, n), replace=False))

    return dict(n_components=n_comp, cycle_rank=cycle_rank,
                mean_degree=deg.mean(), max_degree=deg.max(),
                clustering_coeff=clustering, diameter=diam)


def ph_features(D):
    """Extract persistent homology features."""
    result = ripser(D, distance_matrix=True, maxdim=1)
    h0 = result['dgms'][0]; h1 = result['dgms'][1]

    n_h1 = len(h1)
    if n_h1 > 0:
        pers = h1[:,1] - h1[:,0]
        pers = pers[np.isfinite(pers)]
        total_h1 = pers.sum() if len(pers) > 0 else 0
        max_h1 = pers.max() if len(pers) > 0 else 0
        mean_h1 = pers.mean() if len(pers) > 0 else 0
    else:
        total_h1 = max_h1 = mean_h1 = 0

    return dict(n_H1_bars=n_h1, total_H1=total_h1, max_H1=max_h1, mean_H1=mean_h1)


# ============ MAIN ============
if __name__ == '__main__':
    print(f"Running {N_REPS} replicates × {len(MODELS)} models × {N_SAMPLES} samples")
    print(f"Sequence length: {SEQ_LENGTH} bp, mutation rate: {MU}")
    print("=" * 60)

    records = []
    t0 = time.time()

    for rep in range(N_REPS):
        if rep % 5 == 0:
            elapsed = time.time() - t0
            print(f"  Rep {rep}/{N_REPS} ({elapsed:.0f}s elapsed)")

        for model_name, cfg in MODELS.items():
            D = simulate(model_name, cfg, rep)
            gf = graph_features(D)
            pf = ph_features(D)

            record = dict(model=model_name, rep=rep)
            record.update(gf)
            record.update(pf)
            records.append(record)

    df = pd.DataFrame(records)
    df.to_csv('simulation_results.csv', index=False)
    print(f"\nSimulations complete in {time.time()-t0:.0f}s")
    print(f"Results saved to simulation_results.csv")

    # ============ CLASSIFICATION ============
    print("\n" + "=" * 60)
    print("CLASSIFICATION")
    print("=" * 60)

    feature_cols = ['n_components', 'cycle_rank', 'mean_degree', 'max_degree',
                    'clustering_coeff', 'diameter', 'n_H1_bars', 'total_H1', 'max_H1', 'mean_H1']
    X = df[feature_cols].values
    y = df['model'].values
    labels = ['clonal', 'divergence', 'low_recomb', 'high_recomb']

    rf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Full features
    scores = cross_val_score(rf, X, y, cv=cv)
    print(f"\nAll features CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

    y_pred = cross_val_predict(rf, X, y, cv=cv)
    cm = confusion_matrix(y, y_pred, labels=labels)
    print(f"\nConfusion matrix:")
    print(pd.DataFrame(cm, index=labels, columns=labels))
    print(f"\n{classification_report(y, y_pred, target_names=labels)}")

    # PH only
    ph_cols = ['n_H1_bars', 'total_H1', 'max_H1', 'mean_H1']
    X_ph = df[ph_cols].values
    scores_ph = cross_val_score(rf, X_ph, y, cv=cv)
    print(f"PH-only CV accuracy: {scores_ph.mean():.3f} ± {scores_ph.std():.3f}")

    # Graph only
    graph_cols = ['n_components', 'cycle_rank', 'mean_degree', 'max_degree', 'clustering_coeff', 'diameter']
    X_graph = df[graph_cols].values
    scores_graph = cross_val_score(rf, X_graph, y, cv=cv)
    print(f"Graph-only CV accuracy: {scores_graph.mean():.3f} ± {scores_graph.std():.3f}")

    # Feature importances
    rf.fit(X, y)
    fi = sorted(zip(feature_cols, rf.feature_importances_), key=lambda x: -x[1])
    print(f"\nFeature importances:")
    for fn, imp in fi:
        print(f"  {fn:25s}: {imp:.3f}")

    # Summary stats
    print(f"\nSummary by model:")
    summary = df.groupby('model')[feature_cols].agg(['mean', 'std']).round(3)
    print(summary)

    # Save results
    results = {
        'n_reps': N_REPS,
        'n_samples': N_SAMPLES,
        'seq_length': SEQ_LENGTH,
        'mutation_rate': MU,
        'all_features_cv': round(scores.mean(), 3),
        'all_features_cv_std': round(scores.std(), 3),
        'ph_only_cv': round(scores_ph.mean(), 3),
        'ph_only_cv_std': round(scores_ph.std(), 3),
        'graph_only_cv': round(scores_graph.mean(), 3),
        'graph_only_cv_std': round(scores_graph.std(), 3),
        'confusion_matrix': cm.tolist(),
        'confusion_labels': labels,
        'feature_importances': {fn: round(imp, 3) for fn, imp in fi},
        'summary_by_model': {
            model: {col: {'mean': round(df[df.model==model][col].mean(), 3),
                          'std': round(df[df.model==model][col].std(), 3)}
                    for col in feature_cols}
            for model in labels
        }
    }
    with open('classification_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nAll results saved. Done.")
