# A Fixed Power Normalization for Critical Long-Range Percolation Chemical Distances

**Paper:** [PDF](fixed-power-normalization-critical-lrp-distances.pdf) · [Zenodo record](https://doi.org/10.5281/zenodo.25766785)

**Author:** Yitzchak Shmalo (The Hebrew University of Jerusalem; Axia BRAG Research Partnership)

## Overview

This repository accompanies the paper *"A Fixed Power Normalization for Critical Long-Range Percolation Chemical Distances"*, proving that for the integrated independent critical ($1/|x-y|^{2d}$) long-range percolation model on $\mathbb{Z}^d$ ($d \ge 1$, $\beta > 0$) with forced nearest neighbours:

1. **Exact Power Asymptotic and Scaling Limit (Theorem 1.1):** There exists a finite positive constant $c \in (0, \infty)$ such that $\mathbb{E} D(0, n e_1) \sim c\, n^{\theta}$ as $n \to \infty$ (where $\theta = \theta_d(\beta) \in (0, 1)$ is the distance exponent), and the rescaled fields $n^{-\theta} D(\lfloor n\cdot\rfloor, \lfloor n\cdot\rfloor)$ converge locally uniformly in law to $c M$, where $M$ is the strong $\beta$-LRP metric of Ding, Fan, and Huang normalized by $\mathbb{E} M(0, e_1) = 1$.
2. **Median Normalization Asymptotic (Corollary 1.2):** The median normalization $a_n = \mathrm{med}\, D(0, n\mathbf{1})$ of Ding, Fan, and Huang satisfies $a_n \sim c'\, n^{\theta}$ for a unique $c' \in (0, \infty)$, so the deterministic power $n^\theta$ replaces the moving median scale in their metric convergence theorem.

## Repository Layout

- `code/verify_and_plot.py`: Standalone Python script verifying the deterministic combinatorial, analytic, and Poisson-kernel coupling mechanisms of the proof and regenerating all three vector figures.
- `data/verification_summary.json` and `data/verified_refs.json`: Machine-readable verification outputs and live-verified bibliographic records.

## Reproducibility

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 code/verify_and_plot.py
```

Requires Python 3.10+, `numpy`, and `matplotlib` (runs in under 3 s single-threaded).
