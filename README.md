# The shape of evolution

**Topological data analysis of the geometry of reticulate processes in pathogen genomes.** Feged-Rivadeneira, González-Casabianca, Cárdenas Ramírez, Ángel, Corredor. [Preprint on bioRxiv](https://www.biorxiv.org/content/10.1101/2026.06.18.733071v1); under revision at *PLOS ONE*.

Persistent homology of genetic-distance data promises to detect recombination and other non-tree-like processes. This project asks what it actually recovers, what it cannot, and under which conditions it can be read at all. It supplies an admissibility screen computed before any model is fitted, and a detection threshold calibrated against 109 matrices with known ground truth, with matched negative controls at every setting.

Applied to public data only: MalariaGEN Pf7 (20,864 *Plasmodium falciparum* genomes from 33 countries), the *Arabidopsis thaliana* 1001 Genomes, and an identity-by-descent matrix from the Colombian Pacific coast. A mitochondrial control, which cannot recombine, serves as the negative case.

## Contents

Everything lives in [`topological-evolution/`](topological-evolution/), with its own [detailed README](topological-evolution/README.md):

- Manuscript, supplementary information and a plain-language companion, all in LaTeX.
- [`run_simulations.py`](topological-evolution/run_simulations.py): coalescent simulations under four evolutionary models.
- [`figures/`](topological-evolution/figures/): one script per figure, writing PDF and PNG.
- [`results/`](topological-evolution/results/) and [`data/derived/`](topological-evolution/data/derived/): the numbers cited in the paper and the derived inputs needed to regenerate every figure without rerunning the upstream pipeline.

## License

Code MIT. Public datasets keep the licenses of their original repositories.
