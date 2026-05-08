"""
PIN-of-PINs probe — exploratory pass.

Question: does the topology of the Mapper graph itself (its β_0 and β_1)
carry an evolutionary signal complementary to the topology of the
underlying Vietoris-Rips complex on the samples?

For each of the four empirical systems (Guapi/Cauca, Cambodia mid-sweep,
Arabidopsis, Pf7 regional aggregate) we:
  (1) build a Mapper 1-skeleton with previously-validated parameters
  (2) compute β_0(M), β_1(M) and basic graph statistics on M itself
  (3) compare to the sample-level β_1 already in the manuscript

If meta-β_1 separates the systems in a way that complements the
sample-level β_1 (e.g., Cambodia mid-sweep meta-high but post-sweep
meta-low while sample-level signal differs), the probe succeeds and we
build a full figure. If the two signals just track each other, we
report the redundancy and drop.
"""
import os, json
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.cluster import DBSCAN
import kmapper as km

OUT_DIR = "/sessions/affectionate-tender-faraday/mnt/outputs"
DATA_DIR = "/sessions/affectionate-tender-faraday/mnt/mapper-methods-paper/mapperKD-master/examples/malaria/data"


def mapper_graph(D, lens, eps, min_samples, n_cubes, perc_overlap):
    mapper = km.KeplerMapper(verbose=0)
    g = mapper.map(
        lens=lens.reshape(-1, 1),
        X=D,
        clusterer=DBSCAN(eps=eps, min_samples=min_samples,
                         metric="precomputed"),
        cover=km.Cover(n_cubes=n_cubes, perc_overlap=perc_overlap),
        precomputed=True,
    )
    G = nx.Graph()
    nid = {nm: i for i, nm in enumerate(g["nodes"].keys())}
    members = {nid[nm]: list(m) for nm, m in g["nodes"].items()}
    G.add_nodes_from(range(len(nid)))
    for a, bs in g["links"].items():
        for b in bs:
            G.add_edge(nid[a], nid[b])
    return G, members


def graph_betti(G):
    """beta_0 = #components ; beta_1 = |E| - |V| + beta_0 (cycle rank)."""
    beta0 = nx.number_connected_components(G)
    beta1 = G.number_of_edges() - G.number_of_nodes() + beta0
    return beta0, beta1


# ----------------------------------------------------------
results = {}

# ---- 1. Guapi / Cauca SP ----
print("=" * 60)
print("Guapi / Cauca SP-resistant Pf")
meta = pd.read_csv(f"{DATA_DIR}/data.csv")
D = pd.read_csv(f"{DATA_DIR}/matrix.csv", header=None).values.astype(np.float32)
D = 0.5*(D+D.T); np.fill_diagonal(D, 0.0)
lens = meta["day_ocurrence"].values.astype(float)
G, mem = mapper_graph(D, lens, eps=0.15, min_samples=1,
                      n_cubes=40, perc_overlap=0.7)
b0, b1 = graph_betti(G)
results["Guapi"] = dict(n_samples=int(D.shape[0]),
                        mapper_V=G.number_of_nodes(),
                        mapper_E=G.number_of_edges(),
                        meta_beta0=int(b0), meta_beta1=int(b1),
                        sample_beta1_main=12)  # from manuscript
print(f"  n={D.shape[0]} |V_M|={G.number_of_nodes()} |E_M|={G.number_of_edges()} "
      f"meta-β₀={b0} meta-β₁={b1}  (sample-β₁=12 in main paper)")

# ---- 2. Arabidopsis (relict Spain subset for direct compare) ----
print("=" * 60)
print("Arabidopsis (full 400-sample distance)")
D = np.load(f"{OUT_DIR}/arabidopsis_distance.npy").astype(np.float32)
ameta = pd.read_csv(f"{OUT_DIR}/arabidopsis_metadata.csv")
# 1-D country lens: relict (Spain) -> 0, mid -> 1, expansion -> 2
def lat(c):
    if c in ("Spain", "Portugal", "Italy"): return 0
    if c in ("United Kingdom", "Sweden", "Norway", "Finland"): return 2
    return 1
lens = np.array([lat(c) for c in ameta["country"]], dtype=float)
# small jitter so cubes resolve within country
rng = np.random.default_rng(3)
lens = lens + rng.normal(0, 0.1, size=len(lens))
G, mem = mapper_graph(D, lens, eps=0.10, min_samples=2,
                      n_cubes=14, perc_overlap=0.55)
b0, b1 = graph_betti(G)
results["Arabidopsis"] = dict(n_samples=int(D.shape[0]),
                              mapper_V=G.number_of_nodes(),
                              mapper_E=G.number_of_edges(),
                              meta_beta0=int(b0), meta_beta1=int(b1),
                              sample_beta1_main=None)
print(f"  n={D.shape[0]} |V_M|={G.number_of_nodes()} |E_M|={G.number_of_edges()} "
      f"meta-β₀={b0} meta-β₁={b1}")

# Spain subset
spain_idx = np.where(ameta["country"].values == "Spain")[0]
Ds = D[np.ix_(spain_idx, spain_idx)]
lens_s = np.arange(len(spain_idx)).astype(float)
Gs, _ = mapper_graph(Ds, lens_s, eps=0.10, min_samples=2,
                     n_cubes=8, perc_overlap=0.55)
b0s, b1s = graph_betti(Gs)
results["Arabidopsis_Spain"] = dict(n_samples=len(spain_idx),
                                    mapper_V=Gs.number_of_nodes(),
                                    mapper_E=Gs.number_of_edges(),
                                    meta_beta0=int(b0s), meta_beta1=int(b1s),
                                    sample_beta1_main=15)
print(f"  Spain subset n={len(spain_idx)} meta-β₀={b0s} meta-β₁={b1s}  "
      f"(sample-β₁=15 in main paper)")

# UK subset (sample-beta1 expected near 0)
uk_idx = np.where(ameta["country"].values == "United Kingdom")[0]
if len(uk_idx) >= 8:
    Du = D[np.ix_(uk_idx, uk_idx)]
    lens_u = np.arange(len(uk_idx)).astype(float)
    Gu, _ = mapper_graph(Du, lens_u, eps=0.12, min_samples=1,
                         n_cubes=6, perc_overlap=0.55)
    b0u, b1u = graph_betti(Gu)
    results["Arabidopsis_UK"] = dict(n_samples=len(uk_idx),
                                     mapper_V=Gu.number_of_nodes(),
                                     mapper_E=Gu.number_of_edges(),
                                     meta_beta0=int(b0u), meta_beta1=int(b1u),
                                     sample_beta1_main=0)
    print(f"  UK subset n={len(uk_idx)} meta-β₀={b0u} meta-β₁={b1u}  "
          f"(sample-β₁=0 in main paper)")

# ---- 3. Pf mitochondrial negative control ----
print("=" * 60)
print("Pf mitochondrial (negative control: clonal, expect meta-β₁≈0)")
D = np.load(f"{OUT_DIR}/mito_distance_subsample.npy").astype(np.float32)
lens = np.arange(D.shape[0]).astype(float)  # arbitrary lens
G, _ = mapper_graph(D, lens, eps=0.05, min_samples=2,
                    n_cubes=10, perc_overlap=0.5)
b0, b1 = graph_betti(G)
results["Pf_mito"] = dict(n_samples=int(D.shape[0]),
                          mapper_V=G.number_of_nodes(),
                          mapper_E=G.number_of_edges(),
                          meta_beta0=int(b0), meta_beta1=int(b1),
                          sample_beta1_main=0)
print(f"  n={D.shape[0]} |V_M|={G.number_of_nodes()} |E_M|={G.number_of_edges()} "
      f"meta-β₀={b0} meta-β₁={b1}  (sample-β₁=0 negative control)")

# ---- save and summarise ----
out_json = os.path.join(OUT_DIR, "pin_of_pins_results.json")
with open(out_json, "w") as f:
    json.dump(results, f, indent=2)
print()
print("=" * 60)
print("SUMMARY (system, sample-β₁ vs meta-β₁ on the Mapper graph)")
print("=" * 60)
print(f"{'system':<26}  {'n':>4}  {'|V_M|':>5}  {'|E_M|':>5}  "
      f"{'meta-β₀':>7}  {'meta-β₁':>7}  {'sample-β₁':>9}")
for k, v in results.items():
    s = v.get("sample_beta1_main")
    s_str = "n/a" if s is None else str(s)
    print(f"{k:<26}  {v['n_samples']:>4}  {v['mapper_V']:>5}  {v['mapper_E']:>5}  "
          f"{v['meta_beta0']:>7}  {v['meta_beta1']:>7}  {s_str:>9}")
print()
print(f"wrote {out_json}")
