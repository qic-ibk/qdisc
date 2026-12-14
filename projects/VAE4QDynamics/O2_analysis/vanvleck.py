"""
Van Vleck high-frequency expansion of the driven PXP chain, using the Python recursion
library vV_recur.py (Venkatraman et al., PRL 129, 100601 (2022); same code base as
VanVleckRecursion.jl).

1. Rotating frame (identity at t = 0, T, so U(T) is unchanged), n = round(Delta0/omega):
       H_I(t) = sum_q h_q e^{i q omega t},
       h_q = J_{q-n}(alpha) S+ + J_{-q-n}(alpha) S- + delta N [q = 0],
       alpha = Deltam/omega,  delta = Delta0 - n omega.
2. The library writes K(n) (effective Hamiltonian, order omega^-n) and S(n) (micromotion
   generator) as rational factor x nested-bracket tree over two objects:
       "0" = static part h_0,   "1" = oscillating part sum_{q != 0} h_q e^{iq w t},
       [A,B] = -i[A,B],   X0 = time average,   X/1 = zero-mean time integral (q -> 1/(i q w)).
3. Numerical evaluation. Every tree is multilinear in its leaves and each leaf is a sum of
   operators (S+, S-, N) times scalar Fourier series. A tree is therefore evaluated as
       sum over "words" (nested commutators of S+, S-, N)  x  scalar Fourier series,
   with brackets -> convolutions, "0" -> keep q = 0, "/1" -> divide by i q w.
   Matrices are only formed at the end, once per word.
4. Result:  H_eff = sum_n K(n),  U(T) = e^{iS(0)} e^{-i H_eff T} e^{-iS(0)},
            stroboscopic H_F = e^{iS(0)} H_eff e^{-iS(0)}.
"""
from math import factorial
import numpy as np
import scipy.linalg as la
from scipy.special import jv

import vV_recur as lib


def symbolic_terms(nmax):
    """K(n) and S(n), n = 1..nmax, from the library: lists of (factor, tree)."""
    lib.Kamiltonian.Ks.clear()
    lib.Generator.Ss.clear()
    lib.Kamiltonian.set_H(lib.Terms([lib.Term(0), lib.Term(1)]))       # H = static + oscillating
    K = {n: [(float(t.factor), t) for t in lib.K(n).terms] for n in range(1, nmax + 1)}
    S = {n: [(float(t.factor), t) for t in lib.S(n).terms] for n in range(1, nmax + 1)}
    return K, S


class VanVleck:
    def __init__(self, sec, delta0, deltam, omega, nmax=4, qmax=25):
        n_res = int(np.round(delta0 / omega))
        alpha, delta = deltam / omega, delta0 - n_res * omega
        self.omega, self.nmax = omega, nmax
        M = (nmax + 2) * qmax                       # Fourier grid large enough: no truncation
        self.q = np.arange(-M, M + 1)
        self.M = M
        a = np.where(np.abs(self.q) <= qmax, jv(self.q - n_res, alpha), 0)    # S+ coefficients
        b = np.where(np.abs(self.q) <= qmax, jv(-self.q - n_res, alpha), 0)   # S- coefficients
        c = delta * (self.q == 0)                                              # N coefficient
        static, osc = (self.q == 0), (self.q != 0)
        self.leaf = {0: {"+": a * static, "-": b * static, "N": c},            # leaf "0"
                     1: {"+": a * osc, "-": b * osc}}                           # leaf "1"
        self.leaf = {k: {w: f for w, f in d.items() if np.abs(f).max() > 1e-15}
                     for k, d in self.leaf.items()}
        self.mat = {"+": sec["Sp"], "-": sec["Sp"].T, "N": np.diag(sec["n"])}
        self.K_terms, self.S_terms = symbolic_terms(nmax)
        self._cache = {}

    def _series(self, tree):
        """{word: Fourier coefficients} of a tree (its factor excluded)."""
        if tree.footprint in self._cache:
            return self._cache[tree.footprint]
        if tree.term1 is None:                                   # leaf
            out = dict(self.leaf[tree.rotating])
        else:                                                    # bracket {{A, B}} = -i [A, B]
            out = {}
            for wa, fa in self._series(tree.term1).items():
                for wb, fb in self._series(tree.term2).items():
                    if wa != wb:
                        f = -1j * np.convolve(fa, fb)[self.M:3 * self.M + 1]
                        out[(wa, wb)] = out.get((wa, wb), 0) + f
            keep = (self.q == 0) if tree.rotating == 0 else (self.q != 0)
            out = {w: f * keep for w, f in out.items()}
        if tree.freq_denom:                                      # time integral: 1/(i q w)
            qq = np.where(self.q == 0, 1, self.q)
            out = {w: np.where(self.q == 0, 0, f / (1j * qq * self.omega) ** tree.freq_denom)
                   for w, f in out.items()}
        out = {w: f for w, f in out.items() if np.abs(f).max() > 1e-15}
        self._cache[tree.footprint] = out
        return out

    def _matrix(self, word):
        if word not in self.mat:
            A, B = self._matrix(word[0]), self._matrix(word[1])
            self.mat[word] = A @ B - B @ A
        return self.mat[word]

    def _assemble(self, terms, static):
        coef = {}
        for factor, tree in terms:
            for w, f in self._series(tree).items():
                coef[w] = coef.get(w, 0) + factor * (f[self.M] if static else f.sum())
        d = len(self.mat["N"])
        return sum((c * self._matrix(w) for w, c in coef.items() if abs(c) > 1e-15),
                   np.zeros((d, d), complex))

    def K(self, n):
        """Order-omega^-n term of the effective (van Vleck) Hamiltonian."""
        if n == 0:
            d = len(self.mat["N"])
            return sum((f[self.M] * self.mat[w] for w, f in self.leaf[0].items()), np.zeros((d, d), complex))
        return self._assemble(self.K_terms[n], static=True)

    def S0(self, n):
        """Generator S(n) at t = 0 (stroboscopic kick)."""
        return self._assemble(self.S_terms[n], static=False)

    def H_eff(self, N):
        return sum(self.K(n) for n in range(N + 1))

    def kick(self, N):
        return sum(self.S0(n) for n in range(1, N + 1))


def effective_spectrum(sectors, delta0, deltam, omega, N, kick=True):
    """Quasienergies of sum_{n<=N} K(n) and Z2 overlaps of the stroboscopic Floquet modes
    e^{iS(0)} |eigenstate> (S truncated at order N)."""
    out = []
    for s in sectors:
        vv = VanVleck(s, delta0, deltam, omega, nmax=N)
        E, W = la.eigh(vv.H_eff(N))
        if kick:
            W = la.expm(1j * vv.kick(N)) @ W
        out.append(dict(eps=(E + omega / 2) % omega - omega / 2, ov=np.abs(W.conj().T @ s["z"]) ** 2))
    return out


# ----------------------------------------------------------------------------
# Closed forms (resonance line Delta0 = n omega, delta = 0)
# ----------------------------------------------------------------------------
def c0(alpha, n):
    """K(0) = c0 PXP:  c0 = (-1)^n J_n(alpha)."""
    return (-1) ** n * jv(n, alpha)


def c1(alpha, n, omega):
    """K(1) = c1 [S+, S-]:  omega c1 = sum_{q != 0} J_{q-n}^2 / q
       = J_n(alpha) n! sum_{k<n} (2/alpha)^{n-k} J_k(alpha) / ((n-k) k!)   (prop. to J_n)."""
    return jv(n, alpha) * factorial(n) * sum((2 / alpha) ** (n - k) * jv(k, alpha) / ((n - k) * factorial(k))
                                             for k in range(n)) / omega


def g2(alpha, n, Q=40):
    """At a zero of J_n:  omega^2 K(2) = g2 O2,  O2 = [[S+,S-], S+ - S-] / 6.
    g2 = 6 A,  A = sum_{m != 0} sum_{m' != 0, m} (a_m b_{m'-m} - b_m a_{m'-m}) a_{-m'} / (3 m m'),
    a_q = J_{q-n}(alpha), b_q = J_{-q-n}(alpha)  (second-order van Vleck term with h_0 = 0)."""
    a = lambda k: jv(k - n, alpha)
    b = lambda k: jv(-k - n, alpha)
    rng = range(-Q, Q + 1)
    return 6 * sum((a(m) * b(mp - m) - b(m) * a(mp - m)) * a(-mp) / (3 * m * mp)
                   for m in rng if m for mp in rng if mp not in (0, m))


def O2(sec):
    """O2 = (1/6)[[S+,S-], S+ - S-]
          = sum_i [ PXP_i (1 - (n_{i-2} + n_{i+2})/3) - (1/3)(P s+_i s-_{i+1} s+_{i+2} P + h.c.) ]."""
    Sp, Sm = sec["Sp"], sec["Sp"].T
    C = Sp @ Sm - Sm @ Sp
    return (C @ (Sp - Sm) - (Sp - Sm) @ C) / 6


def O2_terms(sec):
    """The three pieces of O2 in one sector, built in the constrained configuration basis and projected
    with the sector isometry sec["P"] (cached in sec):
        A = sum_i PXP_i,   B = sum_i PXP_i (n_{i-2} + n_{i+2}),   C = sum_i (P s+_i s-_{i+1} s+_{i+2} P + h.c.)
    so that O2 = A - B/3 - C/3 (checked against the commutator form in O2_tunable_check)."""
    if "_O2_terms" in sec:
        return sec["_O2_terms"]
    import scipy.sparse as sp
    st, P = sec["states"], sec["P"]
    L = int(st.max()).bit_length()                  # the state with only site L-1 excited is in the basis
    D = len(st)
    idx = {int(x): i for i, x in enumerate(st)}
    bit = lambda x, j: (x >> (j % L)) & 1
    A, B, C = ([], [], []), ([], [], []), ([], [], [])
    for i, x in enumerate(st):
        x = int(x)
        for j in range(L):
            # PXP_j: flip j if both neighbours are empty (stays inside the constrained space)
            if not bit(x, j - 1) and not bit(x, j + 1):
                y = x ^ (1 << j)
                A[0].append(idx[y]); A[1].append(i); A[2].append(1.0)
                w = bit(x, j - 2) + bit(x, j + 2)
                if w:
                    B[0].append(idx[y]); B[1].append(i); B[2].append(float(w))
            # s+_j s-_{j+1} s+_{j+2}: 010 -> 101 on (j, j+1, j+2); P: the result must be constrained
            if bit(x, j + 1) and not bit(x, j) and not bit(x, j + 2):
                y = x ^ (1 << j) ^ (1 << ((j + 1) % L)) ^ (1 << ((j + 2) % L))
                if y in idx:
                    C[0].append(idx[y]); C[1].append(i); C[2].append(1.0)
                    C[0].append(i); C[1].append(idx[y]); C[2].append(1.0)       # h.c.
    mk = lambda T: (P.T @ sp.csr_matrix((T[2], (T[0], T[1])), shape=(D, D)) @ P).toarray()
    sec["_O2_terms"] = (mk(A), mk(B), mk(C))
    return sec["_O2_terms"]


def O2_tunable(sec, w1, w2):
    """sum_i [ PXP_i (1 - w1 (n_{i-2} + n_{i+2})) - w2 (P s+_i s-_{i+1} s+_{i+2} P + h.c.) ];
    w1 = w2 = 1/3 is O2."""
    A, B, C = O2_terms(sec)
    return A - w1 * B - w2 * C


def O2_tunable_check(L=14):
    """max|O2_tunable(1/3, 1/3) - O2| over both sectors (should be ~1e-15)."""
    from pxp_floquet import z2_sectors
    return max(float(np.abs(O2_tunable(s, 1 / 3, 1 / 3) - O2(s)).max()) for s in z2_sectors(L))


if __name__ == "__main__":
    from scipy.special import jn_zeros
    from pxp_floquet import z2_sectors, floquet_hamiltonian

    print("Symbolic terms from the library (footprint grammar in the module docstring):")
    K, S = symbolic_terms(3)
    for n in (1, 2, 3):
        print(f"  K({n}) = " + "  ".join(f"{f:+.4g}*{t.footprint}" for f, t in K[n]))

    sectors = z2_sectors(14)
    s = sectors[0]
    rel = lambda X, Y: np.linalg.norm(X - Y) / np.linalg.norm(Y)
    # generic point: closed forms of K(0) and K(1)
    om, a = 6.0, 1.3
    for n in (1, 2):
        vv = VanVleck(s, n * om, a * om, om, nmax=1)
        C = s["Sp"] @ s["Sp"].T - s["Sp"].T @ s["Sp"]
        print(f"n={n}, alpha={a}: |K0 - c0 PXP|/|K0| = {rel(vv.K(0), c0(a, n) * s['PXP']):.1e}, "
              f"|K1 - c1 [S+,S-]|/|K1| = {rel(vv.K(1), c1(a, n, om) * C):.1e}")
    # Bessel zero: K(0) = K(1) = 0 and omega^2 K(2) = g2 O2
    om, a = 3.0, jn_zeros(1, 1)[0]
    vv = VanVleck(s, om, a * om, om, nmax=4)
    print(f"J1 zero: |K0| = {np.linalg.norm(vv.K(0)):.1e}, |K1| = {np.linalg.norm(vv.K(1)):.1e}, "
          f"|w^2 K2 - g2 O2|/|w^2 K2| = {rel(om**2 * vv.K(2), g2(a, 1) * O2(s)):.1e}, g2 = {g2(a, 1):.6f}")
    # convergence towards the exact stroboscopic Floquet Hamiltonian
    HF = floquet_hamiltonian(sectors, om, a * om, om)[0]
    for N in (2, 3, 4):
        R = la.expm(1j * vv.kick(N))
        print(f"omega=3, N={N}: |H_F - e^(iS) H_eff e^(-iS)| / |H_F| = {rel(R @ vv.H_eff(N) @ R.conj().T, HF):.3f}")