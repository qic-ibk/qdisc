"""
Driven PXP chain (periodic boundary conditions):

    H(t) = sum_j P_{j-1} X_j P_{j+1} + Delta(t) sum_j n_j ,   Delta(t) = Delta0 + Deltam cos(omega t)

Exact Floquet spectrum and Z2 overlaps, restricted to the two symmetry sectors that contain
the Neel state |Z2> = |1010...>: (momentum k=0, inversion I=+1) and (k=pi, I=-1).

Each sector is a dict with dense matrices
    'PXP' : PXP Hamiltonian        'Sp' : S+ (part of PXP that adds one excitation), S- = Sp.T
    'n'   : excitation number (diagonal of N)                      'z' : components of |Z2>
"""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


# ----------------------------------------------------------------------------
# Hilbert space
# ----------------------------------------------------------------------------
def _states(L):
    """Bitstrings on a ring of L sites with no two neighbouring excitations (sorted)."""
    s = np.arange(2**L, dtype=np.int64)
    ok = (s & ((s << 1) | (s >> (L - 1))) & (2**L - 1)) == 0
    return s[ok]


def _shift(s, L, m):
    m %= L
    return ((s << m) | (s >> (L - m))) & (2**L - 1)


def _mirror(s, L):
    out = np.zeros_like(s)
    for j in range(L):
        out |= ((s >> j) & 1) << (L - 1 - j)
    return out


def z2_sectors(L):
    """Symmetry-resolved PXP model in the two sectors containing |Z2> (L even)."""
    st = _states(L)
    idx = lambda x: np.searchsorted(st, x)
    D = len(st)
    # PXP in the full constrained space (sparse)
    rows, cols = [], []
    for j in range(L):
        free = (((st >> ((j - 1) % L)) & 1) == 0) & (((st >> ((j + 1) % L)) & 1) == 0)
        src = np.nonzero(free)[0]
        rows.append(idx(st[src] ^ (1 << j))); cols.append(src)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    H = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(D, D))
    # orbit representatives under translations and reflection
    images = [_shift(st, L, m) for m in range(L)] + [_shift(_mirror(st, L), L, m) for m in range(L)]
    rep = np.min(images, axis=0)
    reps = np.unique(rep)
    z2 = idx(sum(1 << j for j in range(0, L, 2)))
    sectors = []
    for k, parity, name in ((+1, +1, "k=0, I=+"), (-1, -1, "k=pi, I=-")):
        r, c, v = [], [], []
        col = np.arange(len(reps))
        for m in range(L):            # character: k^m for T^m, parity * k^m for T^m R
            r += [idx(_shift(reps, L, m)), idx(_shift(_mirror(reps, L), L, m))]
            c += [col, col]
            v += [np.full(len(reps), float(k**m)), np.full(len(reps), float(parity * k**m))]
        P = sp.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(D, len(reps)))
        P.sum_duplicates()
        norm = np.sqrt(np.asarray(P.multiply(P).sum(0)).ravel())
        keep = norm > 1e-9
        P = (P[:, keep] @ sp.diags(1 / norm[keep])).tocsr()
        n = np.array([bin(r).count("1") for r in reps[keep]], float)
        PXP = (P.T @ H @ P).toarray()
        Sp = np.where(n[:, None] == n[None, :] + 1, PXP, 0.0)
        # P: isometry sector -> full constrained basis `states` (bit j = site j), for real-space observables
        sectors.append(dict(name=name, PXP=PXP, Sp=Sp, n=n, z=P[z2].toarray().ravel(), P=P, states=st))
    assert abs(sum(np.sum(s["z"] ** 2) for s in sectors) - 1) < 1e-12
    return sectors


# ----------------------------------------------------------------------------
# Exact one-period propagator
# ----------------------------------------------------------------------------
def floquet_unitary(sec, delta0, deltam, omega, dt=None):
    """U(T) in one sector. H(t) = PXP + g(t) N is split into PXP (exponentiated exactly from
    one eigendecomposition) and the diagonal N-flow (integrated exactly, including the drive):
        exp(-i N [Delta0 (t2 - t1) + (Deltam/omega)(sin w t2 - sin w t1)]).
    Strang steps composed into a 4th-order (Yoshida) scheme. Because H(T - t) = H(t) and H is
    real symmetric, U(T) = U(T/2)^T U(T/2): only half a period is integrated."""
    T = 2 * np.pi / omega
    if dt is None:
        dt = 0.1 / max(1.0, abs(delta0) + abs(deltam))
    steps = int(np.ceil(T / 2 / dt))
    h = T / 2 / steps
    w1 = 1 / (2 - 2 ** (1 / 3))
    E, V = la.eigh(sec["PXP"])
    expA = {}
    def A(tau):
        key = round(tau, 14)
        if key not in expA:
            expA[key] = (V * np.exp(-1j * E * tau)) @ V.T
        return expA[key]
    phase = lambda t1, t2: delta0 * (t2 - t1) + deltam / omega * (np.sin(omega * t2) - np.sin(omega * t1))
    U = np.eye(len(E), dtype=complex)
    t = 0.0
    for _ in range(steps):
        for w in (w1, 1 - 2 * w1, w1):
            U = A(w * h / 2) @ U
            U = np.exp(-1j * phase(t, t + w * h) * sec["n"])[:, None] * U
            U = A(w * h / 2) @ U
            t += w * h
    return U.T @ U


def floquet_spectrum(sectors, delta0, deltam, omega):
    """Per sector: quasienergies eps in (-omega/2, omega/2] and overlaps |<Z2|phi>|^2.
    Complex Schur decomposition: orthonormal Floquet modes even when degenerate."""
    T = 2 * np.pi / omega
    out = []
    for s in sectors:
        Tm, Z = la.schur(floquet_unitary(s, delta0, deltam, omega), output="complex")
        out.append(dict(eps=-np.angle(np.diag(Tm)) / T, ov=np.abs(Z.conj().T @ s["z"]) ** 2,
                        modes=Z))
    return out


def floquet_hamiltonian(sectors, delta0, deltam, omega):
    """Exact stroboscopic H_F = (i/T) log U(T) per sector (valid if the band does not wrap)."""
    out = []
    for s, r in zip(sectors, floquet_spectrum(sectors, delta0, deltam, omega)):
        assert np.max(np.abs(r["eps"])) < 0.45 * omega, "quasienergy band wraps"
        out.append((r["modes"] * r["eps"]) @ r["modes"].conj().T)
    return out


def static_spectrum(sectors, H_by_sector):
    """Eigenvalues and Z2 overlaps of a static Hamiltonian given per sector."""
    out = []
    for s, H in zip(sectors, H_by_sector):
        E, V = la.eigh(H)
        out.append(dict(eps=E, ov=np.abs(V.conj().T @ s["z"]) ** 2))
    return out


# ----------------------------------------------------------------------------
# Z2 dynamics from a spectrum
# ----------------------------------------------------------------------------
def z2_fidelity(spec, t):
    """F(t) = |sum_a |c_a|^2 exp(-i eps_a t)|^2 (exact at stroboscopic times t = mT)."""
    eps = np.concatenate([r["eps"] for r in spec])
    ov = np.concatenate([r["ov"] for r in spec])
    return np.abs(np.exp(-1j * np.outer(np.atleast_1d(t), eps)) @ ov) ** 2


def first_revival(spec, threshold=0.1, n=20001):
    """(t_rev, F_rev): first maximum of F(t) after F has dropped below `threshold`.
    The time window (~10 revival periods) is set by the Z2-weighted spectral width, so the
    same call works for PXP (t_rev ~ 5) and for slow Floquet towers (t_rev ~ 10^3)."""
    eps = np.concatenate([r["eps"] for r in spec])
    ov = np.concatenate([r["ov"] for r in spec])
    width = np.sqrt(ov @ eps**2 - (ov @ eps) ** 2)
    t = np.linspace(0, 40 * np.pi / width, n)
    F = z2_fidelity(spec, t)
    i0 = np.argmax(F < threshold)
    peaks = np.nonzero((F[1:-1] > F[:-2]) & (F[1:-1] >= F[2:]))[0] + 1
    peaks = peaks[(peaks > i0) & (F[peaks] > 2 * threshold)]
    if i0 == 0 or len(peaks) == 0:
        return np.nan, np.nan
    tt = np.linspace(t[peaks[0] - 1], t[peaks[0] + 1], 401)   # refine the first revival
    FF = z2_fidelity(spec, tt)
    return tt[np.argmax(FF)], FF.max()
