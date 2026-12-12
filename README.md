<p align="center"><img src="assets/banner.svg" alt="The shape of evolution: what persistent homology can and cannot recover from genetic-distance data" width="100%"></p>

<p align="center">
<a href="https://www.biorxiv.org/content/10.1101/2026.06.18.733071v1"><img src="https://img.shields.io/badge/preprint-bioRxiv-000000?style=flat-square" alt="bioRxiv preprint"></a>
<a href="https://doi.org/10.1101/2026.06.18.733071"><img src="https://img.shields.io/badge/DOI-10.1101%2F2026.06.18.733071-000000?style=flat-square" alt="DOI 10.1101/2026.06.18.733071"></a>
<img src="https://img.shields.io/badge/status-in%20revision%20at%20PLOS%20ONE-000000?style=flat-square" alt="Status: in revision at PLOS ONE">
<img src="https://img.shields.io/badge/code-Python%20%7C%20LaTeX-000000?style=flat-square" alt="Python and LaTeX">
<a href="topological-evolution/LICENSE"><img src="https://img.shields.io/badge/license-MIT-000000?style=flat-square" alt="MIT license"></a>
</p>

Persistent homology turns a genetic-distance matrix into counts of loops and cavities, and those loops are often read as evidence of recombination. This repository tests that reading where the answer is known (coalescent simulations, and a mitochondrial genome that cannot recombine) and then applies it to public genomes from MalariaGEN Pf7, the *Arabidopsis thaliana* 1001 Genomes and the Colombian Pacific coast. It archives the code, derived data and LaTeX source of the May 2026 manuscript (v6). The manuscript has since been revised and narrows several v6 claims, as set out under [Status and limitations](#status-and-limitations).

**Authors:** Alejandro Feged-Rivadeneira, Felipe González-Casabianca, Pablo Cárdenas Ramírez, Andrés Ángel, Vladimir Corredor.

## Highlights

<table>
<tr>
<td align="center" width="25%"><h3>20,864</h3><sub><i>P. falciparum</i> genomes in MalariaGEN Pf7, 33 countries. Public data only.</sub></td>
<td align="center" width="25%"><h3>50 / 50</h3><sub>high-recombination simulations classified correctly (49 / 50 at low recombination)</sub></td>
<td align="center" width="25%"><h3>0.74</h3><sub>four-class accuracy: clonal and divergence histories are not separated</sub></td>
<td align="center" width="25%"><h3>13.4</h3><sub>mean H₁ bars in clonal simulations, which have no recombination at all</sub></td>
</tr>
</table>

- Topological and graph features separate recombining from non-recombining coalescent histories. No recombining run was classified as non-recombining, or the reverse.
- They cannot separate clonal expansion from population divergence. 51 of the 52 classification errors fall between those two models, at chance level, which is why four-class accuracy is 0.74 (± 0.041).
- A loop is not proof of recombination. Clonal simulations still produce 13.4 H₁ bars on average, against 55.0 and 78.3 under low and high recombination. A raw count needs a null and a persistence threshold before it means anything.
- The *P. falciparum* mitochondrial genome, which does not recombine, returns β₁ = 0 on a 300-sample subsample (1,341 variant sites).

<p align="center"><img src="topological-evolution/figures/method_walkthrough.png" alt="The pipeline on a synthetic dataset: filtration, persistence diagram, Mapper graph, UPGMA tree and Point Intersection Network" width="100%"></p>
<p align="center"><sub>The pipeline on a synthetic dataset with one recombinant bridge between two parental lineages: Vietoris-Rips filtration, persistence diagram, Mapper graph, a UPGMA tree in which the loop is invisible, and a Point Intersection Network.</sub></p>

<p align="center"><img src="topological-evolution/figures/classification_panel.png" alt="Confusion matrix and effect sizes for the four simulated evolutionary models" width="85%"></p>
<p align="center"><sub>Simulation experiment, 50 cross-validated replicates per model. Recombining and non-recombining models are never confused with each other; clonal and divergence models are.</sub></p>

## What is here

Everything lives in [`topological-evolution/`](topological-evolution/). Its [README](topological-evolution/README.md) has the file-by-file layout.

| Path | Contents |
|---|---|
| [`the_shape_of_evolution_v6.tex`](topological-evolution/the_shape_of_evolution_v6.tex), [`.pdf`](topological-evolution/the_shape_of_evolution_v6.pdf) | Manuscript, May 2026 version (v6), with the SI appended |
| [`the_shape_of_evolution_v6_SI.tex`](topological-evolution/the_shape_of_evolution_v6_SI.tex), [`.pdf`](topological-evolution/the_shape_of_evolution_v6_SI.pdf), [`si_body.tex`](topological-evolution/si_body.tex), [`si_price_check_table.tex`](topological-evolution/si_price_check_table.tex) | Standalone Supplementary Information |
| [`si_lay_narrative.tex`](topological-evolution/si_lay_narrative.tex), [`.pdf`](topological-evolution/si_lay_narrative.pdf) | Plain-language companion |
| [`run_simulations.py`](topological-evolution/run_simulations.py), [`run_simulations_local.py`](topological-evolution/run_simulations_local.py) | Coalescent simulations: 4 models, 50 replicates each, then features and classifier. The local version adds caching. |
| [`figures/`](topological-evolution/figures/) | Figure scripts and their PDF and PNG outputs |
| [`results/`](topological-evolution/results/) | Classification results, per-replicate simulation features, scenario and synthetic-panel summaries, Price-cochain check |
| [`data/guapi/`](topological-evolution/data/guapi/) | Guapi/Cauca 137 × 137 IBD distance matrix and sample metadata, from Knudson et al. 2020 |
| [`data/derived/`](topological-evolution/data/derived/) | Distance matrices, metadata subsets and persistent-homology summaries for Pf7 regions, Colombia, Cambodia, *Arabidopsis* and the mitochondrial control |

**Data sources, all public.** No new sequences were generated.

- MalariaGEN Pf7, *Plasmodium falciparum*, n = 20,864 genomes from 33 countries: <https://www.malariagen.net/resource/34/>, DOI [10.12688/wellcomeopenres.18681.1](https://doi.org/10.12688/wellcomeopenres.18681.1).
- *Arabidopsis thaliana* 1001 Genomes: <https://1001genomes.org/data/>.
- Guapi/Cauca IBD matrix: Knudson et al. (2020), *Scientific Reports* 10:3756, included in `data/guapi/` for direct reuse.

The files in `data/derived/` let the figures be regenerated without rerunning the upstream subsetting, distance and persistent-homology steps. That upstream pipeline is not part of this repository.

## Reproduce

```bash
git clone https://github.com/alejandrofeged/shapesofevolution.git
cd shapesofevolution/topological-evolution
python -m venv venv && source venv/bin/activate
pip install numpy scipy pandas matplotlib networkx scikit-learn ripser kmapper msprime
```

Figures, from the archived results and derived data. Each script writes a `.pdf` and a `.png` into `figures/`.

```bash
python figures/method_walkthrough.py
python figures/rho_sweep.py
python figures/confusion_matrix_panel.py
python figures/alphabet_zoom_panel.py
python figures/price_cochain_check.py
```

Simulations, 30 to 60 minutes according to the script header. Outputs go to the current folder, not to `results/`.

```bash
PYTHONHASHSEED=0 python run_simulations.py
```

Per-model seeds are derived from Python's string hash, which changes between runs unless `PYTHONHASHSEED` is fixed. The archived `results/` did not record a hash seed, so a rerun will not match those numbers exactly.

The compiled manuscript and SI PDFs are included. `the_shape_of_evolution_v6.tex` does not compile from this folder as it stands: it references four figure files that are not in the repository (`simulation_results_panel.pdf`, `classification_accuracy.pdf`, `evolutionary_simulation_panel.pdf`, `guapi_empirical_panel.pdf`).

## Method in brief

1. **Distances.** Hamming distance on simulated genotypes (msprime, 50 haploid samples, 5,000 bp); identity-by-descent or identity-by-state distances for the empirical systems.
2. **Persistent homology.** Vietoris-Rips filtration with ripser: counts of H₀ and H₁ bars, and total, maximum and mean persistence. For the empirical systems v6 also computes β₂ on the 2-skeleton.
3. **Graph features.** A threshold graph at the 15th percentile of non-zero distances gives components, cycle rank, degree, clustering and diameter.
4. **Classification.** A random forest (500 trees, 5-fold stratified cross-validation) on the ten features, across four models: clonal, divergence, low recombination and high recombination.
5. **Empirical panels.** Mapper and the Point Intersection Network (PIN) describe Pf7 regions, Colombian SP resistance, the Cambodian artemisinin series and *Arabidopsis*. v6 reads them against a catalogue of template complexes (K₁ to K₇), framed as a working hypothesis.

## Status and limitations

**The manuscript.** This repository archives v6, from May 2026. The bioRxiv preprint was posted in June 2026. A revised version is in revision at PLOS ONE, and it narrows what v6 claims:

- A loop in a sampled distance matrix rules out a tree metric. It does not identify its evolutionary cause.
- Topological guarantees are certified against missing genotype calls, with tests over 719 laboratory-cross windows.
- The Cambodian analysis describes sampling composition and within-province distances. It does not identify a national sweep, so the v6 reading of the 2008 to 2018 β₁ trajectory as a selective-sweep transient is not carried forward.

The code for the revised analyses is not in this repository.

**Limits of what is here.**

- In the simulations, both recombining models also carry migration between the split populations (rates 0.002 and 0.02) and the non-recombining models carry none. The classifier separates recombination plus gene flow from their absence. It does not isolate recombination.
- H₁ counts in the simulation features are raw, with no persistence threshold, and β₁ grows with sample size. Pf7 comparisons hold n at 200 per population (172 and 158 where fewer samples pass QC). Matching n does not remove differences in genetic diversity, which also move β₁.
- The mitochondrial control in `data/derived/` is a single 300-sample subsample. The manuscript reports the same result for n up to 2,000 and three seeds; those runs are not archived here.
- Seven empirical panels ship as outputs only. Their scripts (Pf7 regional, *Arabidopsis*, SP resistance, cycle overlay, β₂, mitochondrial control, filtration-scale robustness) are not in the repository.

## Citation

```bibtex
@article{fegedrivadeneira2026shape,
  title   = {The shape of evolution: persistent homology of genetic-distance data as an observable of reticulate processes},
  author  = {Feged-Rivadeneira, Alejandro and Gonz{\'a}lez-Casabianca, Felipe and C{\'a}rdenas Ram{\'i}rez, Pablo and {\'A}ngel, Andr{\'e}s and Corredor, Vladimir},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.1101/2026.06.18.733071}
}
```

A revised version is in revision at PLOS ONE.

## License

Code under the MIT License, see [`topological-evolution/LICENSE`](topological-evolution/LICENSE). Public datasets keep the licenses of their original repositories.

## Contact

Alejandro Feged-Rivadeneira, Tecnológico de Monterrey, alejandrofeged@tec.mx

<p><img src="https://raw.githubusercontent.com/alejandrofeged/alejandrofeged/main/assets/remolinos-banda.jpg" alt="" width="100%"></p>
<p align="center">Part of <a href="https://github.com/alejandrofeged">github.com/alejandrofeged</a> · <a href="https://alejandrofeged.netlify.app/">alejandrofeged.netlify.app</a></p>
