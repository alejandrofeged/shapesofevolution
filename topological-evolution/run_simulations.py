#!/usr/bin/env python3
"""
Coalescent simulations for the topological evolution paper.
Run on your machine: python3 run_simulations.py

Requirements: pip install msprime ripser scikit-learn scipy pandas matplotlib

This script runs 50 replicates × 50 samples under 4 coalescent models,
computes persistent homology, extracts features, and trains a classifier.
Expected runtime: ~30-60 minutes depending on hardware.
"""

import numpy as np
import msprime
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
N_REPS = 50        # replicates per model
N_SAMPLES = 50     # haploid samples (25 per pop for split models)
SEQ_LENGTH = 5000  # bp
MU = 1e-3          # mutation rate per site per gen

MODELS = {
    'clonal': dict(recombination_rate=0, migration_rate=0, split=False),
    'divergence': dict(recombination_rate=0, migration_rate=0, split=True),
    'low_recomb': dict(recombination_rate=5e-4, migration_rate=0.002, split=True),
    'high_recomb': dict(recombination_rate=5e-2, migration_rate=0.02, split=True),
}

# ============ FUNCTIONS ============
def simulate(model_name, cfg, rep):
    """Run one coalescent simulation and return distance matrix."""
    if cfg['split']:
        dem = msprime.Demography()
        dem.add_population(name="A", initial_size=500)
        dem.add_population(name="B", initial_size=500)
        dem.add_population(name="AB", initial_size=1000)
        dem.add_population_split(time=500, derived=["A","B"], ancestral="AB")
        if cfg['migration_rate'] > 0:
            dem.set_migration_rate("A", "B", cfg['migration_rate'])
        ts = msprime.sim_ancestry(
            samples={"A": N_SAMPLES//2, "B": N_SAMPLES//2},
            demography=dem,
            sequence_length=SEQ_LENGTH,
            recombination_rate=cfg['recombination_rate'],
            random_seed=rep*len(MODELS) + hash(model_name) % 1000
        )
    else:
        ts = msprime.sim_ancestry(
            samples=N_SAMPLES,
            sequence_length=SEQ_LENGTH,
            recombination_rate=0,
            population_size=1000,
            random_seed=rep*len(MODELS) + hash(model_name) % 1000
        )
    ts = msprime.sim_mutations(ts, rate=MU, random_seed=rep*len(MODELS) + hash(model_name) % 1000)
    G = ts.genotype_matrix().T  # samples × variants
    if G.shape[1] == 0:
        return np.zeros((G.shape[0], G.shape[0]))
    return squareform(pdist(G, 'hamming'))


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
    
    # All features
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
    print(df.groupby('model')[feature_cols].agg(['mean', 'std']).round(3))
    
    # Save results
    results = {
        'all_features_cv': round(scores.mean(), 3),
        'ph_only_cv': round(scores_ph.mean(), 3),
        'graph_only_cv': round(scores_graph.mean(), 3),
        'confusion_matrix': cm.tolist(),
        'feature_importances': {fn: round(imp, 3) for fn, imp in fi},
    }
    with open('classification_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nAll results saved. Done.")
