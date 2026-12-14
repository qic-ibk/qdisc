import os
import sys

import numpy as np
import scipy.linalg as la

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data_generation"))
import TFIM_dataset as tfim          # noqa: E402
import drivenPXP_dataset as pxp      # noqa: E402


def test_tfim_hamiltonian_spectrum():
    """N = 4 ring at the critical point g = 1: compare with a dense Kronecker construction."""
    N, J, h = 4, 1.0, 1.0
    X = np.array([[0, 1], [1, 0]])
    Z = np.diag([1, -1])

    def op(single, i):
        out = np.array([[1.0]])
        for k in reversed(range(N)):              # bit k <-> Kronecker factor N-1-k
            out = np.kron(out, single if k == i else np.eye(2))
        return out

    H = sum(-J * op(Z, i) @ op(Z, (i + 1) % N) - h * op(X, i) for i in range(N))
    np.testing.assert_allclose(tfim.build_hamiltonian(N, J, h).toarray(), H, atol=1e-12)


def test_tfim_x_basis_and_sampling():
    N = 3
    plus = np.full(2 ** N, 2 ** (-N / 2), dtype=complex)       # |+++>
    amp = tfim.to_x_basis(plus, N)
    assert np.isclose(abs(amp[0]), 1.0)
    s = tfim.sample_snapshots(plus, 50, N, np.random.default_rng(0), basis="x")
    assert (s == 1).all()


def test_pxp_blockade_and_norm():
    out = pxp.run(N=8, Delta1_values=[2.0], Delta0_values=[1.0], n_periods=3, n_sub=20, samples_per_period=2,
                  n_snap_shots=50, out_file=None, verbose=False, check_blockade=False)
    s = out["snapshots"]
    exc = s == 1
    assert not (exc[..., :-1] & exc[..., 1:]).any()
    assert not (exc[..., -1] & exc[..., 0]).any()
    assert out["return_prob"][..., 0] == 1.0
    assert np.all((out["return_prob"] >= 0) & (out["return_prob"] <= 1 + 1e-12))
    np.testing.assert_allclose(out["period_index"], np.arange(7) / 2)


def test_pxp_trotter_converges_to_exact():
    """Return probability after one period vs. a fine-grained piecewise-exact propagation."""
    N, D0, D1, om = 6, 1.5, 3.0, 3.0
    c_idx, _, nexc = pxp.constrained_basis(N)
    H0 = pxp.pxp_in_subspace(N, c_idx)
    psi0 = pxp.initial_vector(N, c_idx, "neel")
    T, n_fine = 2 * np.pi / om, 4000
    dt = T / n_fine
    psi = psi0.copy()
    for k in range(n_fine):
        t = (k + 0.5) * dt
        psi = la.expm(-1j * dt * (H0 + np.diag((D0 + D1 * np.cos(om * t)) * nexc))) @ psi
    exact = abs(np.vdot(psi0, psi)) ** 2
    out = pxp.run(N=N, Delta1_values=[D1], Delta0_values=[D0], omega_values=[om], n_periods=1, n_sub=400,
                  n_snap_shots=1, out_file=None, verbose=False, check_blockade=False)
    assert abs(out["return_prob"][0, 0, 0, 0, -1] - exact) < 1e-4
