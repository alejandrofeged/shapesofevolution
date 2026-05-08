"""
rho-sweep numerical experiment — empirical dose-response of topology to
recombination rate, under a simple Wright-Fisher forward simulator.

The conjecture in the main paper predicts:
  β₁ (and Π₁, cycle rank) should be MONOTONE NONDECREASING in ρ
  over a coalescent-with-recombination regime; the K₃ (recombination)
  template is a named point along that curve, not a discrete state.

If the curves are non-monotone or flat, the K₃ prediction fails and the
framework needs revision.

Why Wright-Fisher and not msprime: msprime requires GSL which is not
available in this environment. A WF forward simulator with explicit
recombination along a 1D sequence reproduces the qualitative shape
expected (decorrelation of segregating sites with increasing ρ, leading
to loop formation in the haplotype neighborhood graph) and is enough for
the dose-response test.
"""
import os, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ripser import ripser
from scipy.spatial.distance import pdist, squareform

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------- Wright-Fisher with recombination ----------
def wf_simulate(N=50, L=200, rho=0.0, mu=1e-2, generations=200, seed=0):
    """
    Simple Wright-Fisher forward simulator.
      N           : diploid-like pop size (we'll treat as N haplotypes)
      L           : number of segregating-site slots (binary alleles)
      rho         : per-site per-generation recombination rate
      mu          : per-site per-generation mutation rate
      generations : how long to run
    Returns an (N × L) 0/1 haplotype matrix at the final generation.
    """
    rng = np.random.default_rng(seed)
    # initialise half-population carriers of allele 1 at random half of sites
    H = rng.integers(0, 2, size=(N, L)).astype(np.int8)
    for g in range(generations):
        # mutation
        mut_mask = rng.random((N, L)) < mu
        if mut_mask.any():
            H = np.where(mut_mask, 1 - H, H)
        # reproduction with recombination
        # sample N new haplotypes; each new one is formed from 2 parents
        # with crossover points determined by rho
        parents_a = rng.integers(0, N, size=N)
        parents_b = rng.integers(0, N, size=N)
        new_H = np.empty_like(H)
        # crossover mask: at each site, flip switch with prob rho
        for i in range(N):
            pa = H[parents_a[i]]
            pb = H[parents_b[i]]
            switches = rng.random(L) < rho
            # initial strand: pa
            strand = np.zeros(L, dtype=bool)  # False = use pa, True = use pb
            flip = False
            for j in range(L):
                if switches[j]:
                    flip = not flip
                strand[j] = flip
            new_H[i] = np.where(strand, pb, pa)
        H = new_H
    return H


def topology_features(H):
    """Given a haplotype matrix, return PH + graph features."""
    if H.shape[1] == 0:
        return dict(beta1=0, Pi1=0.0, cycle_rank=0, n_samples=H.shape[0])
    D = squareform(pdist(H, metric='hamming'))
    r = ripser(D, distance_matrix=True, maxdim=1)
    h1 = r['dgms'][1]
    beta1 = len(h1)
    if beta1:
        pers = h1[:, 1] - h1[:, 0]
        pers = pers[np.isfinite(pers)]
        Pi1 = float(pers.sum())
    else:
        Pi1 = 0.0
    # cycle rank of a threshold neighborhood graph (15th percentile)
    nz = D[D > 0]
    if len(nz):
        th = np.percentile(nz, 15)
        A = ((D > 0) & (D <= th)).astype(int)
        np.fill_diagonal(A, 0)
        n_edges = int(A.sum() // 2)
        # components via BFS
        visited = set(); n_comp = 0
        for s in range(H.shape[0]):
            if s not in visited:
                n_comp += 1
                stack = [s]
                while stack:
                    nd = stack.pop()
                    if nd not in visited:
                        visited.add(nd)
                        stack.extend(np.where(A[nd] > 0)[0].tolist())
        cycle_rank = n_edges - H.shape[0] + n_comp
    else:
        cycle_rank = 0
    return dict(beta1=beta1, Pi1=Pi1, cycle_rank=cycle_rank,
                n_samples=H.shape[0])


# ---------- sweep ----------
def run_sweep(rhos, n_reps=8, N=40, L=150, mu=5e-3, generations=200):
    rows = []
    t0 = time.time()
    for r_i, rho in enumerate(rhos):
        for rep in range(n_reps):
            seed = rep * 1000 + r_i
            H = wf_simulate(N=N, L=L, rho=rho, mu=mu,
                            generations=generations, seed=seed)
            f = topology_features(H)
            f['rho'] = float(rho); f['rep'] = rep
            rows.append(f)
        elapsed = time.time() - t0
        print(f"  rho={rho:.4f}  done ({n_reps} reps, {elapsed:.1f}s total)")
    return pd.DataFrame(rows)


def make_figure(df, out_png, out_pdf):
    rhos = sorted(df['rho'].unique())
    rho_mid = rhos[len(rhos) // 2]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, feat, ylbl in zip(
            axes,
            ['beta1', 'Pi1', 'cycle_rank'],
            [r'$\beta_1$ (number of $H_1$ cycles)',
             r'$\Pi_1$ (total $H_1$ persistence)',
             r'cycle rank of 1-skeleton ($|E|-|V|+\beta_0$)']):
        summ = df.groupby('rho')[feat].agg(['mean', 'std']).reset_index()
        ax.errorbar(summ['rho'], summ['mean'], yerr=summ['std'],
                    fmt='o-', color='#c53030', ecolor='#999',
                    linewidth=1.8, markersize=5, capsize=2)
        # individual points faint
        ax.scatter(df['rho'], df[feat], c='#c53030', s=8, alpha=0.18,
                   zorder=1)
        ax.set_xlabel(r'recombination rate $\rho$ (per site per gen)')
        ax.set_ylabel(ylbl)
        ax.set_xscale('symlog', linthresh=max(1e-6, rhos[1]))
        ax.grid(alpha=0.25)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)

    fig.suptitle(
        r'K$_3$ dose-response — topological features vs recombination rate '
        '(Wright-Fisher, N=40, L=150, μ=5×10⁻³, 200 gens, 8 reps per ρ)',
        fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    print(f'wrote {out_png}')


if __name__ == '__main__':
    # rho-sweep: 0, then log-spaced from 1e-5 to 3e-2
    rhos = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    df = run_sweep(rhos, n_reps=8, N=40, L=150, mu=5e-3, generations=200)
    df.to_csv(os.path.join(OUT_DIR, 'rho_sweep_results.csv'), index=False)
    print('\nSummary:')
    print(df.groupby('rho')[['beta1', 'Pi1', 'cycle_rank']]
          .agg(['mean', 'std']).round(3))
    make_figure(df,
                os.path.join(OUT_DIR, 'rho_sweep.png'),
                os.path.join(OUT_DIR, 'rho_sweep.pdf'))
