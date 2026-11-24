# VAE4QDynamics

Code, data and results of the paper

> **TODO: title** — TODO: authors — [arXiv:TODO](https://arxiv.org/abs/TODO)

Variational autoencoders trained on projective-measurement snapshots of quantum many-body dynamics learn
interpretable latent representations of the Hamiltonian parameters. The trajectory VAE
(`qdisc.dynamics.core.Traj_class_learned_cpVAE`) encodes a whole snapshot trajectory into a single latent vector
and decodes it with an autoregressive transformer whose time dependence is an explicit damped-oscillator expansion
with learned frequencies. This folder contains the notebooks that train and analyse the models (stored with the
outputs of the runs of the paper), the data generation, the datasets, and the exact-diagonalisation / MPS analysis
of the scar dynamics of the driven PXP model and of its effective Hamiltonian O2.

## Contents

```
VAE4QDynamics_TFIM.ipynb       trajectory VAE on quenches of the transverse-field Ising chain
VAE4QDynamics_PXPscars.ipynb   trajectory VAE on the periodically driven PXP chain
data_generation/
    TFIM_dataset.py            TFIM quenches (exact, Krylov)
    drivenPXP_dataset.py       driven PXP chain (Trotterised, blockaded subspace)
data/                          datasets, generated with data_generation/ (not tracked)
O2_analysis/                   Floquet / van Vleck analysis, ED and ring-MPS revival scans, and their results
tests/                         tests of the data generation and of the O2 analysis (pytest)
```

The VAE models, the training objective and the metrics are part of the library (`qdisc.dynamics`, documented in
`nbs/lib_nbs/dynamics/01_core.ipynb`).

## Installation

From the root of the repository:

```bash
pip install -e .                                          # qdisc
pip install -r projects/VAE4QDynamics/requirements.txt    # TeNPy, SymPy, Jupyter, pytest
```

Run the notebooks from this folder (the `O2_analysis` notebooks from `O2_analysis/`), and the tests with
`pytest tests` from this folder.

## Data

The datasets are not stored in the repository. Generate them from this folder (the scripts reproduce the files
used in the paper bit for bit, with fixed seeds):

| file | content | command |
|---|---|---|
| `data/tfim_snapshots_1d.npz` | TFIM, N = 12, g in {1, 1.25, 1.5, 1.75, 2}, 601 times in [0, 30], 1000 X-basis snapshots per time (3.4 MB) | `python data_generation/TFIM_dataset.py --preset train` (~10 s) |
| `data/tfim_snapshots_1d_other_gs.npz` | same for 50 random g in [1, 2] (test set, 35 MB) | `python data_generation/TFIM_dataset.py --preset test` (~2 min, needs JAX) |
| `data/pxp_driven_dataset.npz` | driven PXP, N = 14, 41 x 41 grid of (Delta_m, Delta_0), 451 times, 500 Z-basis snapshots per time (30 Trotter steps per drive period; 0.54 GB, 5.3 GB in memory) | `python data_generation/drivenPXP_dataset.py` (a few hours on one core) |

## Reproducing the results

The notebooks are stored with the outputs (figures and printed values) of the runs used for the paper; running
them again gives the same results, up to round-off between machines and JAX versions. Trained models and analysis
results are pickled next to the notebooks (`*.pkl`, not tracked).

* **`VAE4QDynamics_TFIM.ipynb`** — 10 models for each number of frequencies K in {2, 4, 6, 8, 12, 16, 32, 64};
  latent space vs. magnetisation, generalisation to unseen g, to intermediate and to later times; dependence on K.
* **`VAE4QDynamics_PXPscars.ipynb`** — model trained on six regions of the (Delta_0, Delta_m) plane; reconstruction
  and extrapolation of the staggered magnetisation, latent maps, linear regression of the second latent on the
  snapshots, slow revivals at Bessel zeros, robustness to initialisation and to the training window.
* **`O2_analysis/drivenPXP_ED_MPS.ipynb`** — first-revival fidelity of PXP, O2 and the drive vs. N (ED up to N = 22,
  ring MPS for N = 50, 100), and the (w1, w2) map of the tunable O2.
* **`O2_analysis/expansion_check_and_spectrum.ipynb`** — checks of the van Vleck expansion and of the identities of
  Appendix A; spectrum of O2 and PXP and the scar tower.

### Numerical settings

The notebooks run JAX in 64-bit mode and with the non-partitionable threefry PRNG
(`jax_threefry_partitionable = False`, the default of JAX < 0.5). Both settings were in effect when the results of
the paper were produced (64-bit mode was switched on implicitly by importing NetKet), and keeping them makes the
seeds in the notebooks reproduce the original random streams.

### Conventions

* Spins are +/-1. TFIM: measurement in the X basis, +1 <-> |+>. PXP: +1 <-> Rydberg excitation.
* PXP model: `H(t) = Omega sum_i P X_i P + (Delta_0 + Delta_m cos(omega t)) sum_i n_i`, Omega = 1, omega = 3; time in
  the PXP notebook is in units of the drive period 2 pi / omega.
* Objective: negative log-likelihood per spin + gamma * KL per snapshot (+ beta * total correlation; beta = 0 in
  all experiments).
* MIG: computed with a single latent coordinate (the most informative one), for which it is the normalised mutual
  information between that coordinate and the observable (`get_mig_jax(z, m)[0][0, 0]`).

## O2 analysis

`O2_analysis/` is self-contained (NumPy/SciPy, TeNPy for MPS, SymPy for the van Vleck recursion):

* `pxp_floquet.py` — Z2 symmetry sectors of the PXP ring, exact Floquet operator and spectrum, revivals.
* `vanvleck.py` — van Vleck high-frequency expansion to arbitrary order using `vV_recur.py`
  (third-party, MIT, see `THIRD_PARTY_LICENSES.md`); closed forms of the leading terms; O2 and its tunable version.
* `o2_spectrum.py` — spectrum of O2 / PXP, symmetry checks and scar-tower analysis.
* `mps_revivals.py`, `mps_ring.py` — MPS time evolution (TeNPy) on open chains and on rings (folded ordering),
  with ED cross-checks (`python mps_revivals.py --check`, `python mps_ring.py --check`).
* `scan_pbc.py` — driver of the ED / MPS revival scans (`python scan_pbc.py --help`).
* Results used in the paper: `scan_pbc_runs/` (ED and MPS runs of the N scan), `scan_pbc_runs_O2tunable/summary.npz`
  (first revivals of all (w1, w2) runs) and `all_first_rev_fid_O2tunable.npy` (the (w1, w2) map). The 2720 per-run
  files of the (w1, w2) scan (192 MB) are not tracked; they are recreated by the scan cells of
  `drivenPXP_ED_MPS.ipynb`.

## Citation

```bibtex
@article{TODO,
  title   = {TODO},
  author  = {TODO},
  journal = {TODO},
  year    = {TODO},
}
```
