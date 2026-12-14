# VAE4QDynamics


Code, data and results of the paper

> **Interpretable machine learning of quantum dynamics reveals slow
> scars in driven Rydberg arrays** — P. de Schoulepnikoff, H. Poulsen
> Nautrup, M. Serbyn, H. J. Briegel and G. Muñoz-Gil —
> [arXiv:2612.18565](https://arxiv.org/abs/2612.18565)

Datasets and trained models: [Hugging Face
datasets](https://huggingface.co/datasets/PaulinDS/VAE4QDynamics) ·
[Hugging Face models](https://huggingface.co/PaulinDS/VAE4QDynamics)
(see [Data and trained models](#data-and-trained-models)).

In this project, we adapted the VAE to handle data from quantum
dynamics: time series of projective measurements. The encoder compresses
an entire time series into a few latent variables, and an autoregressive
decoder generates snapshots at any requested time, including times
beyond the training window. The VAE thereby learns a representation of
the parameter space that highlights the various dynamical regimes, and
its active latent variables point to the observables needed to
distinguish them.

This VAE acting on trajectories of measurements
([`qdisc.dynamics.core.Traj_class_learned_cpVAE`](https://qic-ibk.github.io/qdisc/lib_nbs/dynamics/core.html#traj_class_learned_cpvae))
is implemented using transformer layers. The decoder handles time
explicitly through a damped Galerkin head: a sum of damped oscillations
whose frequencies, decay rates and amplitudes are learned from the
latent variables. The method is benchmarked on a quench of the
transverse-field Ising chain and then applied to a periodically driven
Rydberg chain (PXP model), where it singles out slow many-body scars at
the zeros of Bessel functions. This folder contains the notebooks that
train and analyse the models (stored with the outputs of the runs of the
paper), the data generation, and further analyses of these slow scars
(effective Hamiltonian *O*<sub>2</sub>, exact and MPS revivals).

<figure>
<img src="figs/VAE4QDynamics_architecture.svg"
alt="Architecture of the trajectory VAE" />
<figcaption aria-hidden="true">Architecture of the trajectory
VAE</figcaption>
</figure>

The encoder embeds a time series of snapshots 𝒳 of shape (B, T, N)
(batch, times, sites), applies $L\_{\rm enc}$ transformer layers that
alternate self-attention over the sites and over the times, pools the
result over time and then over space, and projects it onto the mean *μ*
and the standard deviation *σ* of the latent posterior. The decoder is
autoregressive over the sites: it embeds the previous outcomes *x*
(causal self-attention) and the sampled latents *z* (cross-attention) in
$L\_{\rm dec}$ transformer layers, and a dense projection gives the
site-resolved basis vectors *Φ*. The damped Galerkin head combines them
with time-dependent coefficients set by *z* and returns the measurement
distribution *p*(**x**(*t*<sub>*k*</sub>)|**z**, *t*<sub>*k*</sub>) at
any time *t*<sub>*k*</sub>.

# Contents

    VAE4QDynamics_TFIM.ipynb       trajectory VAE on quenches of the transverse-field Ising chain
    VAE4QDynamics_PXPscars.ipynb   trajectory VAE on the driven PXP chain
    data_generation/
        TFIM_dataset.py            TFIM quenches (exact, Krylov)
        drivenPXP_dataset.py       driven PXP chain (Trotterised, blockaded subspace)
    data/                          datasets: download from Hugging Face or generate with data_generation
    O2_analysis/                   Floquet / van Vleck analysis, ED and ring-MPS revival scans, and their results
    tests/                         tests of the data generation and of the O2 analysis (pytest)
    figs/                          architecture figure

The VAE models, the training objective and the metrics are part of the
library (`qdisc.dynamics`, documented in
`nbs/lib_nbs/dynamics/01_core.ipynb` and on the [documentation
website](https://qic-ibk.github.io/qdisc/lib_nbs/dynamics/core.html)).

# Installation

From the root of the repository:

``` bash
pip install -e .                                          # qdisc
pip install -r projects/VAE4QDynamics/requirements.txt    # TeNPy, SymPy, Jupyter, pytest
```

# Data and trained models

The datasets and the trained models of the paper are available on
Hugging Face:

- datasets:
  [`PaulinDS/VAE4QDynamics`](https://huggingface.co/datasets/PaulinDS/VAE4QDynamics)
  (dataset repository),
- trained models:
  [`PaulinDS/VAE4QDynamics`](https://huggingface.co/PaulinDS/VAE4QDynamics)
  (model repository).

To download them, from this folder (`pip install huggingface_hub`):

``` python
from huggingface_hub import snapshot_download

# datasets -> data/
snapshot_download(repo_id="PaulinDS/VAE4QDynamics", repo_type="dataset", allow_patterns="*.npz", local_dir="data")
# trained models -> this folder (next to the notebooks)
snapshot_download(repo_id="PaulinDS/VAE4QDynamics", allow_patterns="*.pkl", local_dir=".")
```

<table>
<colgroup>
<col style="width: 50%" />
<col style="width: 50%" />
</colgroup>
<thead>
<tr>
<th>file</th>
<th>content</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>data/tfim_snapshots_1d.npz</code></td>
<td>TFIM, N = 12, g in {1, 1.25, 1.5, 1.75, 2}, 601 times in [0, 30],
1000 X-basis snapshots per time (3.4 MB)</td>
</tr>
<tr>
<td><code>data/tfim_snapshots_1d_other_gs.npz</code></td>
<td>same for 50 random g in [1, 2] (test set, 35 MB)</td>
</tr>
<tr>
<td><code>data/pxp_driven_dataset.npz</code></td>
<td>driven PXP, N = 14, 41 x 41 grid of (Delta_m, Delta_0), 451 times
(10 per drive period), 500 Z-basis snapshots per time (30 Trotter steps
per drive period; 0.54 GB, 5.3 GB in memory)</td>
</tr>
<tr>
<td><code>VAE4QDynamics_PXPscars_TrajClass_VAE_data.pkl</code></td>
<td>trained model of the driven PXP chain (parameters and training
history)</td>
</tr>
<tr>
<td><code>VAE4QDynamics_TFIM_TrajClassK8_VAE_data_model0.pkl</code></td>
<td>TFIM model with K = 8 used in Fig. 2a, b (model 0 of the K = 8 run:
parameters, training history, latents, decoder samples)</td>
</tr>
</tbody>
</table>

The dataset card on Hugging Face describes the arrays and conventions,
the model card the content of the pickles and how to load the models
outside the notebooks. With the downloaded models, the training cells
can be skipped:

- `VAE4QDynamics_PXPscars.ipynb`: in the training section, run the cell
  that selects the training set; in the training cell, keep only the
  definition of `VAE` and replace the training loop by
  `with open('VAE4QDynamics_PXPscars_TrajClass_VAE_data.pkl', 'rb') as f: data = pickle.load(f)`;
  skip the cell that writes this pickle. The results section then runs
  as is.
- `VAE4QDynamics_TFIM.ipynb`: the file contains model 0 of the K = 8 run
  only. In the results section, replace the cell that loads
  `VAE4QDynamics_TFIM_TrajClassK8_VAE_data.pkl` by
  `with open('VAE4QDynamics_TFIM_TrajClassK8_VAE_data_model0.pkl', 'rb') as f: data = pickle.load(f)`
  followed by `params, latvar = data['params'], data['latvar']`; the
  cells of Fig. 2a then run as is, and the decoder samples of Fig. 2b
  are in `data['S_reconstructed']`. Fig. 2c and the K scan need the 10
  models of each K, i.e. the training cells.

The datasets can also be regenerated, from this folder, with the scripts
of `data_generation/`:

``` bash
python data_generation/TFIM_dataset.py --preset train   # ~10 s
python data_generation/TFIM_dataset.py --preset test    # ~2 min, needs JAX
python data_generation/drivenPXP_dataset.py             # a few hours on one core
```

# Reproducing the results

The notebooks are stored with the outputs (figures and printed values)
of the runs used for the paper; running them again gives the same
results, up to round-off between machines and JAX versions. Trained
models and analysis results are pickled next to the notebooks (`*.pkl`,
not tracked). Each notebook starts with a description of the system, the
hyperparameters and the correspondence between the notation of the paper
and that of the code.

<table>
<colgroup>
<col style="width: 33%" />
<col style="width: 33%" />
<col style="width: 33%" />
</colgroup>
<thead>
<tr>
<th>paper</th>
<th>notebook</th>
<th>section</th>
</tr>
</thead>
<tbody>
<tr>
<td>Fig. 2a–c</td>
<td><code>VAE4QDynamics_TFIM.ipynb</code></td>
<td>Results of the model of the main text</td>
</tr>
<tr>
<td>TFIM appendix: influence of the number of modes K</td>
<td><code>VAE4QDynamics_TFIM.ipynb</code></td>
<td>Dependence on the number of frequencies K</td>
</tr>
<tr>
<td>Fig. 3a, b</td>
<td><code>VAE4QDynamics_PXPscars.ipynb</code></td>
<td>Dataset, Latent space</td>
</tr>
<tr>
<td>Driven-PXP appendix: training and reconstruction</td>
<td><code>VAE4QDynamics_PXPscars.ipynb</code></td>
<td>Reconstruction, Latent space</td>
</tr>
<tr>
<td>Driven-PXP appendix: robustness of the latent representation</td>
<td><code>VAE4QDynamics_PXPscars.ipynb</code></td>
<td>Robustness of the latent representation</td>
</tr>
<tr>
<td>Driven-PXP appendix: regression of z_2</td>
<td><code>VAE4QDynamics_PXPscars.ipynb</code></td>
<td>Linear regression of z_2</td>
</tr>
<tr>
<td>Fig. 4a</td>
<td><code>O2_analysis/drivenPXP_ED_MPS.ipynb</code></td>
<td>Revivals vs system size</td>
</tr>
<tr>
<td>Appendix: weighting the terms of O2</td>
<td><code>O2_analysis/drivenPXP_ED_MPS.ipynb</code></td>
<td>Weighting the two terms of O2</td>
</tr>
<tr>
<td>Appendix: high-frequency expansion at Bessel zeros (checks), O2 and
PXP spectra</td>
<td><code>O2_analysis/expansion_check_and_spectrum.ipynb</code></td>
<td>all</td>
</tr>
<tr>
<td>Table of g_2</td>
<td><code>O2_analysis/vanvleck.py</code></td>
<td><code>g2(alpha, n)</code></td>
</tr>
</tbody>
</table>

The time traces behind Fig. 4b (half-chain entanglement entropy) are
stored in `O2_analysis/scan_pbc_runs/*.npz` (key `S_half`).

- **`VAE4QDynamics_TFIM.ipynb`** — 10 models for each number of
  frequencies K in {2, 4, 6, 8, 12, 16, 32}; latent space
  vs. magnetisation, generalisation to unseen g, to intermediate and to
  later times; dependence on K.
- **`VAE4QDynamics_PXPscars.ipynb`** — model trained on patches of the
  (Delta_0, Delta_m) plane; reconstruction and extrapolation of the
  staggered magnetisation, latent maps, linear regression of the second
  latent on the snapshots, slow revivals at Bessel zeros, robustness to
  initialisation and to the training window.
- **`O2_analysis/drivenPXP_ED_MPS.ipynb`** — first-revival fidelity of
  PXP, O2 and the drive vs. N (ED up to N = 22, ring MPS for N = 50,
  100), and the (w1, w2) map of the tunable O2.
- **`O2_analysis/expansion_check_and_spectrum.ipynb`** — checks of the
  van Vleck expansion and of the identities of the appendix; spectrum of
  O2 and PXP and the scar tower.

## Numerical settings

The notebooks run JAX in 64-bit mode and with the non-partitionable
threefry PRNG (`jax_threefry_partitionable = False`, the default of JAX
\< 0.5). Both settings were in effect when the results of the paper were
produced (64-bit mode was switched on implicitly by importing NetKet),
and keeping them makes the seeds in the notebooks reproduce the original
random streams.

## Conventions

- Spins are +/-1. TFIM: measurement in the X basis, +1 \<-\> |+\>. PXP:
  measurement in the Z basis, +1 \<-\> Rydberg excitation; sublattice A
  (excited in the Néel state) is formed by the even code indices 0, 2,
  …, i.e. the odd sites 1, 3, … when the sites are numbered from 1 as in
  the paper.
- PXP model:
  `H(t) = Omega sum_i P X_i P + (Delta_0 + Delta_m cos(omega t)) sum_i n_i`,
  Omega = 1, omega = 3; time in the PXP notebook is in units of the
  drive period 2 pi / omega.
- Objective: negative log-likelihood per spin + gamma \* KL per snapshot
  (+ beta \* total correlation). The KL weight beta of the paper is
  `gamma` in the code; the total-correlation weight `beta` is 0 in all
  experiments.
- Galerkin head: `num_freqs` is the number of frequencies K of the paper
  and `num_basis` = P + 1 the number of basis vectors (8 in all
  experiments, i.e. P = 7).
- Latent variables: the latents are sorted by their mean log-variance;
  z_1 and z_2 of the paper are `latvar['mu0']` and `latvar['mu1']`
  (means of the encoder). Plot labels of the form mu_k use the original
  index k of the latent neuron.
- MIG: computed with a single latent coordinate (the most informative
  one), for which it is the normalised mutual information between that
  coordinate and the observable (`get_mig_jax(z, m)[0][0, 0]`); this is
  the MI of the paper.

# O2 analysis

`O2_analysis/` is self-contained (NumPy/SciPy, TeNPy for MPS, SymPy for
the van Vleck recursion):

- `pxp_floquet.py` — Z2 symmetry sectors of the PXP ring, exact Floquet
  operator and spectrum, revivals.
- `vanvleck.py` — van Vleck high-frequency expansion to arbitrary order
  using `vV_recur.py` (third-party, MIT, see `THIRD_PARTY_LICENSES.md`);
  closed forms of the leading terms; O2 and its tunable version.
- `o2_spectrum.py` — spectrum of O2 / PXP, symmetry checks and
  scar-tower analysis.
- `mps_revivals.py`, `mps_ring.py` — MPS time evolution (TeNPy) on open
  chains and on rings (folded ordering), with ED cross-checks
  (`python mps_revivals.py --check`, `python mps_ring.py --check`).
- `scan_pbc.py` — driver of the ED / MPS revival scans
  (`python scan_pbc.py --help`).
- Results used in the paper: `scan_pbc_runs/` (ED and MPS runs of the N
  scan), `scan_pbc_runs_O2tunable/summary.npz` (first revivals of all
  (w1, w2) runs) and `all_first_rev_fid_O2tunable.npy` (the (w1, w2)
  map). The 2720 per-run files of the (w1, w2) scan (192 MB) are not
  tracked; they are recreated by the scan cells of
  `drivenPXP_ED_MPS.ipynb`.

# Citation

``` bibtex
@misc{deschoulepnikoff2026interpretablemachinelearningquantum,
      title={Interpretable machine learning of quantum dynamics reveals slow scars in driven Rydberg arrays},
      author={Paulin de Schoulepnikoff and Hendrik Poulsen Nautrup and Maksym Serbyn and Hans J. Briegel and Gorka Muñoz-Gil},
      year={2026},
      eprint={2612.18565},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2612.18565},
}
```
