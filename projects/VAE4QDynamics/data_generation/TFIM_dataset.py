"""Snapshot dataset of quenches in the 1D transverse-field Ising model (PBC).

    H = -J sum_i Z_i Z_{i+1} - h sum_i X_i,     h = g J,

on a ring of N sites, starting from the product state (cos theta |up> + sin theta |down>)^N
(theta = pi/4: all spins along +x). The state is evolved exactly (Krylov,
``scipy.sparse.linalg.expm_multiply``) and sampled with projective
measurements in the X (default) or Z basis.

Convention: bit 0 <-> eigenvalue +1, bit 1 <-> eigenvalue -1 of the measured
Pauli operator; snapshots are +/-1 spins.

Output (``.npz``): ``snapshots`` int8 (g, time, shot, site), ``g_values``,
``times`` and all parameters.

Reproduce the two datasets of the paper (bit-for-bit)::

    python data_generation/TFIM_dataset.py --preset train   # data/tfim_snapshots_1d.npz
    python data_generation/TFIM_dataset.py --preset test    # data/tfim_snapshots_1d_other_gs.npz

The ``test`` preset draws its 50 values of g uniformly in [1, 2] with JAX (as
in the paper); ``--preset test`` therefore needs ``jax``.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply


def build_hamiltonian(N: int, J: float, h: float) -> sp.csr_matrix:
    """Nearest-neighbour TFIM on a ring as a complex sparse CSR matrix (Z basis).

    Bit value 0 -> sigma^z = +1, bit value 1 -> sigma^z = -1.
    """
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)
    bits = ((states[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)
    spins = 1 - 2 * bits                                 # (dim, N), entries +/-1

    # -J sum_<ij> Z_i Z_j on the ring (bonds (i, i+1 mod N))
    diag = np.zeros(dim, dtype=np.float64)
    for i, j in [(0, N - 1)] + [(i, i + 1) for i in range(N - 1)]:
        diag += spins[:, i] * spins[:, j]
    H = sp.diags(-J * diag, dtype=np.complex128, format="csr")

    # -h sum_i X_i (flips bit i)
    if h != 0.0:
        rows = np.empty(N * dim, dtype=np.int64)
        cols = np.empty(N * dim, dtype=np.int64)
        for i in range(N):
            rows[i * dim:(i + 1) * dim] = states ^ (1 << i)
            cols[i * dim:(i + 1) * dim] = states
        vals = np.full(N * dim, -h, dtype=np.complex128)
        H = H + sp.coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsr()
    return H


def to_x_basis(psi: np.ndarray, N: int) -> np.ndarray:
    """Amplitudes of |psi> in the sigma^x product eigenbasis (fast Walsh-Hadamard).

    |+> -> bit 0 (sigma^x = +1), |-> -> bit 1 (sigma^x = -1).
    """
    a = np.array(psi, dtype=np.complex128, copy=True)
    for i in range(N):
        a = a.reshape(-1, 2, 1 << i)          # axis 1 <-> bit i
        x = a[:, 0, :].copy()
        y = a[:, 1, :].copy()
        a[:, 0, :] = x + y
        a[:, 1, :] = x - y
    return a.reshape(-1) * 2.0 ** (-0.5 * N)


def sample_snapshots(psi, n_shots, N, rng, basis="x"):
    """Projective measurements of all spins in the X or Z basis -> (n_shots, N) +/-1."""
    if basis == "x":
        psi = to_x_basis(psi, N)
    elif basis != "z":
        raise ValueError(f"basis must be 'x' or 'z', got {basis!r}")
    probs = np.abs(psi) ** 2
    probs /= probs.sum()
    idx = rng.choice(probs.size, size=n_shots, p=probs)
    bits = ((idx[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)
    return 1 - 2 * bits


def run(N: int = 12,
        J: float = 1.0,
        g_values=(1.0, 1.25, 1.5, 1.75, 2.0),
        theta: float = np.pi / 4,
        T_max: float = 30.0,
        n_times: int = 601,
        n_shots: int = 1000,
        seed: int = 0,
        basis: str = "x",
        out_file: str | None = "tfim_snapshots.npz",
        verbose: bool = True):
    """Generate the snapshot dataset. ``out_file=None`` skips writing to disk.

    Returns ``(snapshots, times, g_values)`` with snapshots of shape
    (len(g_values), n_times, n_shots, N).
    """
    g_values = np.asarray(g_values, dtype=float)
    rng = np.random.default_rng(seed)
    times = np.linspace(0.0, T_max, n_times)

    dim = 1 << N
    if theta == 0.0:
        psi0 = np.zeros(dim, dtype=np.complex128)
        psi0[0] = 1.0                                   # |up ... up>
    else:
        single = np.array([np.cos(theta), np.sin(theta)], dtype=np.complex128)
        psi0 = np.array([1.0 + 0j])
        for _ in range(N):
            psi0 = np.kron(single, psi0)                # (cos t |up> + sin t |down>)^N

    snapshots = np.empty((len(g_values), n_times, n_shots, N), dtype=np.int8)
    if verbose:
        print(f"N = {N}, Hilbert dim = {dim:,}, {len(g_values)} values of g, "
              f"{n_times} times in [0, {T_max}], {n_shots} shots, basis {basis}")

    t0_total = time.time()
    for ig, g in enumerate(g_values):
        t0 = time.time()
        H = build_hamiltonian(N, J, g * J)
        psi_t = expm_multiply(-1j * H, psi0, start=times[0], stop=times[-1],
                              num=n_times, endpoint=True)
        for it in range(n_times):
            snapshots[ig, it] = sample_snapshots(psi_t[it], n_shots, N, rng, basis)
        if verbose:
            print(f"  g={g:6.4f}   {time.time() - t0:6.2f} s")

    if out_file is not None:
        np.savez_compressed(
            out_file, snapshots=snapshots, g_values=g_values, times=times,
            N=N, J=J, n_shots=n_shots, theta=theta, basis=basis, seed=seed,
            initial_state="(cos(theta)|up> + sin(theta)|down>)^N",
            axes="(g, time, shot, site)")
        if verbose:
            print(f"Total {time.time() - t0_total:.1f} s. Wrote {out_file} "
                  f"({os.path.getsize(out_file) / 1e6:.2f} MB)")
    return snapshots, times, g_values


def test_g_values():
    """The 50 random values of g in [1, 2] of the generalisation (test) set.

    Drawn with JAX exactly as for the paper (64-bit mode, non-partitionable
    threefry, the defaults of the JAX version used at the time).
    """
    import jax
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_threefry_partitionable", False)
    key = jax.random.PRNGKey(45379)
    return tuple(jax.random.uniform(key, minval=1.0, maxval=2.0, shape=(50,)).tolist())


PRESETS = {
    "train": dict(g_values=(1.0, 1.25, 1.5, 1.75, 2.0), seed=9273,
                  out_file="data/tfim_snapshots_1d.npz"),
    "test": dict(g_values=None, seed=5643, out_file="data/tfim_snapshots_1d_other_gs.npz"),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--out", default=None, help="output file (default: see presets)")
    args = ap.parse_args()
    cfg = dict(PRESETS[args.preset])
    if cfg["g_values"] is None:
        cfg["g_values"] = test_g_values()
    cfg["out_file"] = args.out or cfg["out_file"]
    os.makedirs(os.path.dirname(cfg["out_file"]) or ".", exist_ok=True)
    run(N=12, J=1.0, theta=np.pi / 4, T_max=30.0, n_times=601, n_shots=1000, basis="x", **cfg)
