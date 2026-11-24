"""Snapshot dataset of the periodically driven PXP chain.

Hamiltonian (Rydberg-blockaded chain, PBC or OBC), with n_i the excitation number:

    H(t) = Omega * sum_i P_{i-1} X_i P_{i+1} + Delta(t) * sum_i n_i,
    Delta(t) = Delta0 + Delta1 * cos(omega t).

The state is evolved exactly in the blockaded subspace with a second-order
(Strang) splitting: n_sub sub-steps per drive period, exact PXP propagator
(from one diagonalisation) and exact diagonal detuning kicks evaluated at the
sub-step mid-points. Snapshots are projective Z-basis measurements.

Bit/spin convention: bit 1 = ground state |o>, bit 0 = Rydberg excitation |*>;
snapshots are spins s = 1 - 2 * bit, i.e. s = +1 for an excited atom.

Output (``.npz``):
    snapshots       int8, (init, omega, Delta1, Delta0, time, shot, site)
    period_index    times in units of the drive period T = 2 pi / omega
    return_prob, stag_mag, entropy   exact diagnostics on the same grid
    (Loschmidt echo, staggered magnetisation, half-chain von Neumann entropy)
    plus all parameters.

Reproduce the dataset used in the paper (N = 14, 41 x 41 grid, 45 periods,
10 samples per period, 500 shots; ~5.3 GB uncompressed, ~0.54 GB on disk;
bit-for-bit identical to the published file)::

    python data_generation/drivenPXP_dataset.py --out data/pxp_driven_dataset.npz

Time-step error: the paper dataset uses n_sub = 30 sub-steps per period
(dt = T/30 ~ 0.07 at omega = 3). Compared with a converged integration
(n_sub = 600) this changes the return probability and the staggered
magnetisation by up to ~0.05 for |Delta| <~ 10 and up to ~0.1-0.15 at the
largest drive amplitudes (Delta1 ~ 16) over 45 periods. Pass e.g.
``--n_sub 300`` for a converged dataset.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import scipy.sparse as sp


def constrained_basis(N, bc="pbc"):
    """Blockaded basis: returns (c_idx, spins_c, nexc_c).

    ``c_idx`` are the allowed bit strings (no two neighbouring excitations; with
    PBC also not on the pair (N-1, 0)), ``spins_c`` the corresponding +/-1 spins
    and ``nexc_c`` the number of excitations of each basis state.
    """
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)
    bits = ((states[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)   # 1 = |o>, 0 = |*>
    excited = bits == 0
    bad = (excited[:, :-1] & excited[:, 1:]).any(axis=1)
    if bc == "pbc":
        bad = bad | (excited[:, -1] & excited[:, 0])
    elif bc != "obc":
        raise ValueError("bc must be 'pbc' or 'obc'")
    ok = ~bad
    c_idx = states[ok]
    spins_c = (1 - 2 * bits[ok]).astype(np.float64)
    nexc_c = excited[ok].sum(axis=1).astype(np.float64)
    return c_idx, spins_c, nexc_c


def pxp_in_subspace(N, c_idx, Omega=1.0, bc="pbc"):
    """Dense (real symmetric) Omega * PXP restricted to the blockaded subspace."""
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)
    bits = (states[:, None] >> np.arange(N)[None, :]) & 1
    rows, cols = [], []
    for i in range(N):
        if bc == "pbc":
            allowed = (bits[:, (i - 1) % N] == 1) & (bits[:, (i + 1) % N] == 1)
        else:
            allowed = np.ones(dim, dtype=bool)
            if i - 1 >= 0:
                allowed &= bits[:, i - 1] == 1
            if i + 1 <= N - 1:
                allowed &= bits[:, i + 1] == 1
        src = states[allowed]
        rows.append(src ^ (1 << i))
        cols.append(src)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    vals = np.full(rows.size, Omega, dtype=np.float64)
    H = sp.coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsr()
    Hc = H[c_idx][:, c_idx].toarray()
    return 0.5 * (Hc + Hc.T)


def initial_vector(N, c_idx, kind, bc="pbc"):
    """'neel' = |*o*o...> (even sites excited) or 'vacuum' = |oo...o>."""
    if kind == "neel":
        if bc == "pbc" and N % 2 != 0:
            raise ValueError("the Neel state respects the PBC blockade only for even N")
        bit = np.empty(N, dtype=np.int64)
        bit[0::2] = 0
        bit[1::2] = 1
    elif kind == "vacuum":
        bit = np.ones(N, dtype=np.int64)
    else:
        raise ValueError("kind must be 'neel' or 'vacuum'")
    k = int((bit * (1 << np.arange(N))).sum())
    pos = int(np.searchsorted(c_idx, k))
    if pos >= len(c_idx) or c_idx[pos] != k:
        raise RuntimeError(f"initial state {kind!r} not in the constrained subspace")
    psi = np.zeros(len(c_idx), dtype=np.complex128)
    psi[pos] = 1.0
    return psi


_UX = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
_UY = (1 / np.sqrt(2)) * np.array([[1, -1j], [1, 1j]], dtype=np.complex128)


def sample_snapshots(psi_c, c_idx, n_shots, N, rng):
    """Z-basis projective measurements; returns (n_shots, N) int8 spins."""
    p = np.abs(psi_c) ** 2
    p /= p.sum()
    sel = rng.choice(len(c_idx), size=n_shots, p=p)
    k = c_idx[sel]
    bits = ((k[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)
    return (1 - 2 * bits).astype(np.int8)


def sample_shadows(psi_full, n_shots, N, rng):
    """Random-Pauli (classical-shadow) measurements.

    Returns (n_shots, 2N) int8, interleaving the basis of each site (2 = X,
    3 = Y, 4 = Z) and the +/-1 outcome.
    """
    out = np.empty((n_shots, 2 * N), dtype=np.int8)
    for s in range(n_shots):
        basis = rng.integers(0, 3, size=N)            # 0 = X, 1 = Y, 2 = Z
        T = psi_full.reshape([2] * N)                 # tensor axis a <-> site N-1-a
        for site in range(N):
            b = basis[site]
            if b == 2:
                continue
            U = _UX if b == 0 else _UY
            ax = N - 1 - site
            T = np.moveaxis(np.tensordot(U, T, axes=([1], [ax])), 0, ax)
        p = np.abs(T.reshape(-1)) ** 2
        p /= p.sum()
        k = int(rng.choice(p.size, p=p))
        bits = (k >> np.arange(N)) & 1
        out[s, 0::2] = (basis + 2).astype(np.int8)
        out[s, 1::2] = (1 - 2 * bits).astype(np.int8)
    return out


def _half_chain_entropy(psi_full, N):
    NA = N // 2
    sv = np.linalg.svd(psi_full.reshape(1 << (N - NA), 1 << NA), compute_uv=False)
    p = sv ** 2
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)))


def run(N: int = 14,
        boundary_conditions: str = "pbc",
        omega_values=(3.0,),
        Delta1_values=None,
        Delta0_values=None,
        Omega: float = 1.0,
        initial_states=("neel",),
        n_periods: int = 15,
        n_sub: int = 50,
        n_snap_shots: int = 200,
        samples_per_period: int = 1,
        n_shadow_shots: int = 100,
        seed: int = 0,
        out_file: str | None = "pxp_driven_dataset.npz",
        compute_diagnostics: bool = True,
        compute_shadows: bool = False,
        check_blockade: bool = True,
        verbose: bool = True):
    """Generate the dataset; see the module docstring.

    ``n_sub`` Trotter sub-steps per drive period; ``samples_per_period``
    measurements per period (1 = stroboscopic), must divide ``n_sub``.
    ``out_file=None`` skips writing to disk. Returns a dict with the arrays.
    """
    bc = boundary_conditions
    if Delta1_values is None:
        Delta1_values = np.linspace(0.0, 6.0, 15)
    if Delta0_values is None:
        Delta0_values = np.linspace(0.0, 6.0, 15)
    omega_values = np.atleast_1d(np.asarray(omega_values, float))
    Delta1_values = np.atleast_1d(np.asarray(Delta1_values, float))
    Delta0_values = np.atleast_1d(np.asarray(Delta0_values, float))
    if n_sub % samples_per_period != 0:
        raise ValueError("n_sub must be divisible by samples_per_period")
    rng = np.random.default_rng(seed)

    c_idx, spins_c, nexc_c = constrained_basis(N, bc)
    Dc = len(c_idx)
    E, V = np.linalg.eigh(pxp_in_subspace(N, c_idx, Omega, bc))
    Vh = V.conj().T
    stag_sign = (-1.0) ** np.arange(N)

    stride = n_sub // samples_per_period
    n_t = n_periods * samples_per_period + 1
    period_index = np.arange(n_t) / samples_per_period        # in units of the drive period
    shape = (len(initial_states), len(omega_values), len(Delta1_values), len(Delta0_values), n_t)

    if verbose:
        snap_gb = np.prod(shape) * n_snap_shots * N / 1e9
        shad_gb = np.prod(shape) * n_shadow_shots * 2 * N / 1e9 if compute_shadows else 0
        print(f"N={N}  bc={bc}  constrained dim D_c={Dc}  (full 2^N={1 << N})")
        print(f"omega  : {np.round(omega_values, 3)}")
        print(f"Delta1 : {np.round(Delta1_values, 3)}")
        print(f"Delta0 : {np.round(Delta0_values, 3)}")
        print(f"init   : {initial_states}   periods={n_periods}  n_sub={n_sub}  "
              f"samples/period={samples_per_period}")
        print(f"memory : snapshots {snap_gb:.2f} GB" + (f", shadows {shad_gb:.2f} GB" if compute_shadows else ""))

    snaps = np.empty(shape + (n_snap_shots, N), dtype=np.int8)
    if compute_shadows:
        shads = np.empty(shape + (n_shadow_shots, 2 * N), dtype=np.int8)
    if compute_diagnostics:
        ret, ms, ent = np.empty(shape), np.empty(shape), np.empty(shape)

    def embed(psi_c):
        full = np.zeros(1 << N, dtype=np.complex128)
        full[c_idx] = psi_c
        return full

    def measure(idx, psi_c, psi0_c):
        snaps[idx] = sample_snapshots(psi_c, c_idx, n_snap_shots, N, rng)
        if compute_shadows or compute_diagnostics:
            full = embed(psi_c)
        if compute_shadows:
            shads[idx] = sample_shadows(full, n_shadow_shots, N, rng)
        if compute_diagnostics:
            ret[idx] = abs(np.vdot(psi0_c, psi_c)) ** 2
            ms[idx] = np.mean(stag_sign * ((np.abs(psi_c) ** 2) @ spins_c))
            ent[idx] = _half_chain_entropy(full, N)

    t0 = time.time()
    for ii, kind in enumerate(initial_states):
        psi0_c = initial_vector(N, c_idx, kind, bc)
        for io, omega in enumerate(omega_values):
            dt = 2 * np.pi / omega / n_sub
            P_full = (V * np.exp(-1j * E * dt)) @ Vh
            P_half = (V * np.exp(-1j * E * dt / 2)) @ Vh
            cos_term = np.cos(omega * (np.arange(n_sub) + 0.5) * dt)      # mid-point drive
            for j1, D1 in enumerate(Delta1_values):
                if verbose:
                    print(f"  {kind} omega={omega:g}: Delta1 {j1 + 1}/{len(Delta1_values)}  "
                          f"[{time.time() - t0:.0f}s]", flush=True)
                for j0, D0 in enumerate(Delta0_values):
                    kick = np.exp(-1j * dt * np.outer(D0 + D1 * cos_term, nexc_c))   # (n_sub, D_c)
                    psi = psi0_c.copy()
                    measure((ii, io, j1, j0, 0), psi, psi0_c)
                    it = g = 0                                   # g: global sub-step counter
                    for _ in range(n_periods):
                        for m in range(n_sub):
                            if g % stride == 0:
                                psi = P_half @ psi               # open a measurement segment
                            psi = kick[m] * psi
                            if (g + 1) % stride == 0:
                                psi = P_half @ psi               # close the segment and measure
                                it += 1
                                measure((ii, io, j1, j0, it), psi, psi0_c)
                            else:
                                psi = P_full @ psi               # two merged half steps
                            g += 1

    if check_blockade:
        exc = snaps == 1
        n_bad = int((exc[..., :-1] & exc[..., 1:]).sum())
        if bc == "pbc":
            n_bad += int((exc[..., -1] & exc[..., 0]).sum())
        print(f"[{'ok' if n_bad == 0 else 'WARN'}] blockade: {n_bad} adjacent excitations in the snapshots")

    result = dict(snapshots=snaps, omega_values=omega_values, Delta1_values=Delta1_values,
                  Delta0_values=Delta0_values, Omega=Omega, N=N, boundary_conditions=bc,
                  initial_states=np.array(initial_states), period_index=period_index,
                  n_periods=n_periods, samples_per_period=samples_per_period, n_sub=n_sub,
                  n_snap_shots=n_snap_shots, seed=seed,
                  axes="(init, omega, Delta1, Delta0, time, shot, site)",
                  drive="H(t) = Omega sum_i P X_i P + (Delta0 + Delta1 cos(omega t)) sum_i n_i")
    if compute_shadows:
        result.update(shadows=shads, n_shadow_shots=n_shadow_shots)
    if compute_diagnostics:
        result.update(return_prob=ret, stag_mag=ms, entropy=ent)

    if out_file is not None:
        np.savez_compressed(out_file, **result)
        if verbose:
            print(f"Total {time.time() - t0:.1f}s. Wrote {out_file} "
                  f"({os.path.getsize(out_file) / 1e6:.1f} MB), snapshots {snaps.shape}")
    return result


#: parameters of the dataset used in the paper
PAPER = dict(N=14, boundary_conditions="pbc", omega_values=(3.0,),
             Delta1_values=np.linspace(0.0, 16.0, 41), Delta0_values=np.linspace(-10.0, 10.0, 41),
             Omega=1.0, initial_states=("neel",), n_periods=45, n_sub=30, samples_per_period=10,
             n_snap_shots=500, seed=0, compute_diagnostics=True, compute_shadows=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/pxp_driven_dataset.npz")
    ap.add_argument("--n_sub", type=int, default=PAPER["n_sub"],
                    help="Trotter sub-steps per drive period (paper: 30; must be a multiple of 10)")
    ap.add_argument("--seed", type=int, default=PAPER["seed"])
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    run(**{**PAPER, "n_sub": args.n_sub, "seed": args.seed}, out_file=args.out)
