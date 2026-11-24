"""
MPS time evolution of Z2 revivals in large open chains (TeNPy), L up to ~100.

Models (open boundary conditions, Rydberg blockade built into every term):
  pxp     H = PXP = sum_k P_{k-1} X_k P_{k+1}
  O2      H = O2  = [[S+,S-], S+ - S-] / 6     (leading Floquet Hamiltonian at a Bessel zero)
  driven  H(t) = PXP + Delta(t) N,  Delta(t) = Delta0 + Deltam cos(omega t)   (the actual drive)

Why evolution and not DMRG: revivals are a quench from |Z2>, so the relevant MPS method is real-time
evolution, not ground-state search. Static models: short W^II warm-up (grows the bond dimension, which two-site
TDVP cannot do correctly for 4- and 5-site terms from a product state), then two-site TDVP (no Trotter
error). Driven model: W^II MPO exponentials (2nd order) of the Magnus step generators.

Driven model: we evolve in the frame co-rotating with theta(t) = n omega t + alpha sin(omega t),
    H_I(t) = e^{i theta} S+ + e^{-i theta} S- + delta N,
which has no large on-site terms. |<Z2|psi>| and all Z-basis observables are identical in both frames.
Since [H_I(t1), H_I(t2)] = 2i sin(theta1 - theta2) C (+0 if delta = 0), with C = [S+,S-], each step
uses the 4th-order Magnus generator
    Omega_step = (1/dt)[ a S+ + a* S- ] + b C (+ delta N),
    a = int_t^{t+dt} e^{i theta},   b = (1/dt) int int_{t<t2<t1<t+dt} sin(theta1 - theta2),
which is exact up to O(dt^5) per step; the remaining error is the W^II exponentiation (O(dt^3) per step).

Boundary convention: operators are restricted from the infinite chain by dropping projectors on
missing sites; S+_OBC = sum_k P_{k-1} sigma+_k P_{k+1}. C and O2 are then defined as the commutators
of these OBC operators; their local forms below include the resulting edge corrections and are
checked against exact diagonalisation (python mps_revivals.py --check).

Exact diagonalisation (--ed): the same three models on the full constrained Hilbert space of the
open chain (dimension Fib(L+2), practical up to L ~ 22), with identical observables and output
format, so ED and MPS files can be overlaid directly. Static models are evolved with
eigendecomposition (small L) or Krylov expm_multiply; the driven model uses the same rotating-frame
Magnus generator as the MPS code, applied exactly with expm_multiply.

Outputs (npz, MPS and ED): times t, fidelity F(t) = |<Z2|psi(t)>|^2, fidelity density f = -ln F / L,
staggered imbalance I(t) = (N_A - N_B)/(L/2), von Neumann entanglement entropy (natural log)
S(t) across the central bond (between sites L/2-1 and L/2) and the full profile S_profile[t, b]
across every bond b = 0..L-2 (bond b separates sites 0..b from b+1..L-1), bond dimension chi
(MPS; for ED the Schmidt rank of the central cut). The co-rotating frame of the driven model differs
from the lab frame by a product of single-site phases, so F, I and S are frame independent.

Examples
  python mps_revivals.py --check                                  # ED validation (~5 min)
  python mps_revivals.py --ed --model O2 --L 20 --tmax 16         # exact reference, same format
  python mps_revivals.py --model pxp --L 100 --tmax 12 --chi 128
  python mps_revivals.py --model O2  --L 100 --tmax 16 --chi 128
  python mps_revivals.py --model driven --L 100 --delta0 3 --deltam 11.4951 --omega 3 --tmax 70 --dt 0.02 --chi 32
Convergence: always repeat with larger --chi and smaller --dt; quantities that change are not converged.
"""
import argparse
import time
import numpy as np
from scipy.special import roots_legendre

from tenpy.linalg import np_conserved as npc
from tenpy.networks.site import Site
from tenpy.networks.mps import MPS
from tenpy.models.lattice import Chain
from tenpy.models.model import CouplingMPOModel
from tenpy.algorithms.tdvp import TwoSiteTDVPEngine
import tenpy

tenpy.tools.misc.setup_logging(to_stdout=None)   # silence TeNPy logging

# ----------------------------------------------------------------------------
# Local operators: basis |g> = |0> (index 0), |r> = |1> (index 1)
# ----------------------------------------------------------------------------
OPS = {"n": np.diag([0.0, 1.0]), "P": np.diag([1.0, 0.0]),
       "Sp": np.array([[0.0, 0.0], [1.0, 0.0]]), "Sm": np.array([[0.0, 1.0], [0.0, 0.0]])}
OPS["X"] = OPS["Sp"] + OPS["Sm"]


def rydberg_site():
    leg = npc.LegCharge.from_trivial(2)
    return Site(leg, ["g", "r"], **{k: v.astype(complex) for k, v in OPS.items()})


# ----------------------------------------------------------------------------
# Hamiltonian terms as explicit (coefficient, [(site, op), ...]) lists, OBC
# ----------------------------------------------------------------------------
def _place(L, pattern, coef):
    """Place a pattern [(offset, op)] with absolute offsets; drop P outside the chain,
    discard the term if any other operator falls outside."""
    out = []
    for site, op in pattern:
        if 0 <= site < L:
            out.append((site, op))
        elif op != "P":
            return None
    return (coef, out)


def terms_flip(L, phase=1.0):
    """phase * S+ + conj(phase) * S-   (phase = 1: PXP)."""
    T = []
    for k in range(L):
        T.append(_place(L, [(k - 1, "P"), (k, "Sp"), (k + 1, "P")], phase))
        T.append(_place(L, [(k - 1, "P"), (k, "Sm"), (k + 1, "P")], np.conj(phase)))
    return [t for t in T if t is not None]


def terms_C(L, coef=1.0):
    """C = [S+, S-] = sum_j P Z_j P + sum_j (P sigma+_j sigma-_{j+1} P + h.c.)  (OBC)."""
    T = []
    for j in range(L):
        T.append(_place(L, [(j - 1, "P"), (j, "n"), (j + 1, "P")], coef))
        T.append(_place(L, [(j - 1, "P"), (j, "P"), (j + 1, "P")], -coef))
        if j + 1 < L:
            T.append(_place(L, [(j - 1, "P"), (j, "Sp"), (j + 1, "Sm"), (j + 2, "P")], coef))
            T.append(_place(L, [(j - 1, "P"), (j, "Sm"), (j + 1, "Sp"), (j + 2, "P")], coef))
    return [t for t in T if t is not None]


def terms_O2(L, coef=1.0):
    """O2 = (1/6)[C, S+ - S-] with OBC:
       sum_k (s+_k + s-_k) (1 + Q_{k-2} + Q_{k+2}) / 3  -  (1/3) sum_i (P s+ s- s+ P + h.c.),
       Q_{k+-2} = P_{k+-2} in the bulk, 1 if k+-1 exists but k+-2 does not, 0 if k+-1 does not."""
    T = []
    for k in range(L):
        for f in ("Sp", "Sm"):
            core = [(k - 1, "P"), (k, f), (k + 1, "P")]
            T.append(_place(L, core, coef / 3))
            for side in (-1, +1):
                nb1, nb2 = k + side, k + 2 * side
                if not (0 <= nb1 < L):
                    continue                      # Q = 0
                if 0 <= nb2 < L:
                    T.append(_place(L, core + [(nb2, "P")], coef / 3))
                else:
                    T.append(_place(L, core, coef / 3))   # Q = 1
        if k + 2 < L:
            T.append(_place(L, [(k - 1, "P"), (k, "Sp"), (k + 1, "Sm"), (k + 2, "Sp"), (k + 3, "P")], -coef / 3))
            T.append(_place(L, [(k - 1, "P"), (k, "Sm"), (k + 1, "Sp"), (k + 2, "Sm"), (k + 3, "P")], -coef / 3))
    return [t for t in T if t is not None]


def terms_N(L, coef):
    return [(coef, [(k, "n")]) for k in range(L)] if coef != 0 else []


# ----------------------------------------------------------------------------
# TeNPy model from a term list
# ----------------------------------------------------------------------------
class TermListModel(CouplingMPOModel):
    def init_sites(self, model_params):
        return rydberg_site()

    def init_lattice(self, model_params):
        L = model_params.get("L", 10)
        return Chain(L, self.init_sites(model_params), bc="open", bc_MPS="finite")

    def init_terms(self, model_params):
        for coef, ops in model_params.get("terms", []):
            if abs(coef) < 1e-15:
                continue
            ops = sorted(ops)
            if len(ops) == 1:
                self.add_onsite_term(coef, ops[0][0], ops[0][1])
            else:
                self.add_multi_coupling_term(coef, [s for s, _ in ops], [o for _, o in ops],
                                             ["Id"] * (len(ops) - 1))


def build_model(L, terms):
    return TermListModel(dict(L=L, terms=terms, explicit_plus_hc=False, sort_mpo_legs=False))


# ----------------------------------------------------------------------------
# Observables
# ----------------------------------------------------------------------------
def z2_mps(sites):
    return MPS.from_product_state(sites, ["r" if k % 2 == 0 else "g" for k in range(len(sites))], bc="finite",
                                  unit_cell_width=len(sites))


def measure(psi, z2):
    """F, imbalance, central-bond entropy, max bond dimension, entropy profile (all L-1 bonds)."""
    L = psi.L
    F = abs(z2.overlap(psi)) ** 2
    n = np.real(psi.expectation_value("n"))
    imb = (n[0::2].sum() - n[1::2].sum()) / (L / 2)
    prof = np.asarray(psi.entanglement_entropy())       # natural log; entry b = bond (b, b+1)
    return F, imb, prof[L // 2 - 1], max(psi.chi), prof


# ----------------------------------------------------------------------------
# Evolution
# ----------------------------------------------------------------------------
def magnus_coeffs(theta, t, dt, nq=12):
    """a = (1/dt) int e^{i theta}, b = (1/dt) int int_{t2<t1} sin(theta1 - theta2), Gauss-Legendre."""
    x, w = roots_legendre(nq)
    s = t + dt * (x + 1) / 2
    ws = w * dt / 2
    a = np.sum(ws * np.exp(1j * theta(s))) / dt
    b = 0.0
    for s1, w1 in zip(s, ws):          # inner integral over [t, s1]
        s2 = t + (s1 - t) * (x + 1) / 2
        w2 = w * (s1 - t) / 2
        b += w1 * np.sum(w2 * np.sin(theta(s1) - theta(s2)))
    return a, b / dt


def expmpo_step_mpos(H_MPO, dt):
    """W^II second-order step: U ~ U2 U1 with complex sub-steps (as in TeNPy ExpMPOEvolution)."""
    return [H_MPO.make_U(-(1.0 + 1j) / 2.0 * dt * 1j, approximation="II"),
            H_MPO.make_U(-(1.0 - 1j) / 2.0 * dt * 1j, approximation="II")]


def apply_mpos(psi, Us, trunc_params):
    for U in Us:
        U.apply(psi, dict(compression_method="zip_up", trunc_params=trunc_params))


def run(model, L, tmax, dt, chi, svd_min=1e-10, delta0=0.0, deltam=0.0, omega=1.0,
        n_meas=None, verbose=True, method="hybrid", t_warm=0.5, dt_warm=None, checkpoint=None,
        samples_per_period=15):
    """Static models: method 'hybrid' (default) = W^II steps of size dt_warm up to t_warm (grows the
    bond dimension, which two-site TDVP cannot do correctly for 4- and 5-site terms starting from a
    product state), then two-site TDVP with step dt; 'tdvp' or 'expmpo' use one integrator throughout.
    Driven model: W^II steps with the 4th-order Magnus generator; the T/dt step propagators are
    precomputed once (they are T-periodic) and applied cyclically. dt is adjusted so that T/dt is an integer."""
    sites = [rydberg_site() for _ in range(L)]
    z2 = z2_mps(sites)
    psi = z2.copy()
    trunc = dict(chi_max=chi, svd_min=svd_min)
    rec = dict(t=[0.0], F=[1.0], imb=[1.0], S=[0.0], chi=[1], S_profile=[np.zeros(L - 1)])
    t0 = time.time()

    def record(t):
        for k, v in zip(("t", "F", "imb", "S", "chi", "S_profile"), (t,) + measure(psi, z2)):
            rec[k].append(v)
        if checkpoint is not None and len(rec["t"]) % 10 == 0:
            checkpoint(rec)
        if verbose and len(rec["t"]) % 5 == 0:
            print(f"  t={t:8.2f}  F={rec['F'][-1]:.3e}  I={rec['imb'][-1]:+.3f}  "
                  f"S={rec['S'][-1]:.3f}  chi={rec['chi'][-1]}  [{time.time()-t0:.0f}s]", flush=True)

    if model in ("pxp", "O2"):
        terms = terms_flip(L) if model == "pxp" else terms_O2(L)
        M = build_model(L, terms)
        n_steps = int(round(tmax / dt))
        every = max(1, n_steps // (n_meas or n_steps))
        t = 0.0
        if method in ("hybrid", "expmpo"):
            dtw = dt if method == "expmpo" else (dt_warm or dt / 5)
            Us = expmpo_step_mpos(M.H_MPO, dtw)
            t_end = tmax if method == "expmpo" else min(t_warm, tmax)
            k = 0
            every_w = every if method == "expmpo" else max(1, int(round(every * dt / dtw)))
            while t < t_end - 1e-12:
                apply_mpos(psi, Us, trunc)
                t += dtw; k += 1
                if k % every_w == 0:
                    record(t)
        if method in ("hybrid", "tdvp") and t < tmax - 1e-12:
            eng = TwoSiteTDVPEngine(psi, M, dict(dt=dt, N_steps=every, trunc_params=trunc))
            while t < tmax - 1e-9:
                eng.run()
                t += every * dt
                record(t)
    elif model == "driven":
        n_res = int(np.round(delta0 / omega))
        delta = delta0 - n_res * omega
        alpha = deltam / omega
        theta = lambda s: n_res * omega * s + alpha * np.sin(omega * s)
        T = 2 * np.pi / omega
        spp = samples_per_period
        n_per = spp * int(np.ceil(T / (spp * dt)))       # steps per period, multiple of spp
        dt = T / n_per
        steps = []
        for k in range(n_per):                     # one period of step propagators
            a, b = magnus_coeffs(theta, k * dt, dt)
            M = build_model(L, terms_flip(L, a) + terms_C(L, b) + terms_N(L, delta))
            steps.append(expmpo_step_mpos(M.H_MPO, dt))
        if verbose:
            print(f"  precomputed {n_per} step propagators per period (dt={dt:.4f}) [{time.time()-t0:.0f}s]", flush=True)
        n_steps = int(round(tmax / dt))
        every = n_per // spp                              # stroboscopic times are always recorded
        for step in range(n_steps):
            apply_mpos(psi, steps[step % n_per], trunc)
            if (step + 1) % every == 0:
                record((step + 1) * dt)
    else:
        raise ValueError(model)
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["f"] = -np.log(np.maximum(rec["F"], 1e-300)) / L
    if model == "driven":                                 # stroboscopic subset t = mT
        T = 2 * np.pi / omega
        m = np.round(rec["t"] / T)
        strobo = np.abs(rec["t"] - m * T) < 1e-6
        rec["strobo"] = strobo
    return rec


def first_revival(t, f, refine=False):
    """First revival from the fidelity density f = -ln F / L (well defined for any L):
    the first local minimum of f after f has risen to its first maximum, provided it lies
    below half of that maximum. Returns (t_rev, f_rev).
    refine=True fits a parabola through the three samples around the minimum (ln F is quadratic
    near a revival peak), which removes the dependence on the sampling interval. Use it for
    continuous-time data; for stroboscopic (driven) data the sampled values are the observable."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    i_max = np.argmax(np.r_[np.diff(f) < 0, False] & (f > 0.5 * f.max()))   # first peak of f
    pk = np.nonzero((f[1:-1] < f[:-2]) & (f[1:-1] <= f[2:]))[0] + 1
    pk = pk[(pk > i_max) & (f[pk] < 0.5 * f[i_max])]
    if not len(pk):
        return np.nan, np.nan
    k = pk[0]
    if refine and 0 < k < len(f) - 1:
        c2, c1, c0 = np.polyfit(t[k - 1:k + 2] - t[k], f[k - 1:k + 2], 2)
        if c2 > 0:
            dt_star = -c1 / (2 * c2)
            if abs(dt_star) <= max(t[k + 1] - t[k], t[k] - t[k - 1]):
                return t[k] + dt_star, c0 - c1**2 / (4 * c2)
    return t[k], f[k]


# ----------------------------------------------------------------------------
# Exact diagonalisation (OBC, full constrained space)
# ----------------------------------------------------------------------------
class ED:
    """Open chain in the constrained basis (no two neighbouring excitations); bit k = site k."""

    def __init__(self, L):
        import scipy.sparse as sp
        self.L = L
        st = np.arange(2**L, dtype=np.int64)
        self.states = st[(st & (st >> 1)) == 0]
        self.D = len(self.states)
        self.index = {int(x): i for i, x in enumerate(self.states)}
        self.n = np.array([bin(int(x)).count("1") for x in self.states], float)
        self.z2 = self.index[sum(1 << k for k in range(0, L, 2))]
        bits = (self.states[:, None] >> np.arange(L)) & 1
        self.sign_AB = np.where(np.arange(L) % 2 == 0, 1.0, -1.0)
        self.bits = bits.astype(float)
        self.Sp = self.op(terms_flip_only(L, "Sp"))
        self.Sm = self.Sp.T.tocsr()
        self.C = (self.Sp @ self.Sm - self.Sm @ self.Sp).tocsr()
        self.N = sp.diags(self.n).tocsr()
        # bipartitions: for bond b (sites 0..b | b+1..L-1), row/column index of each basis state
        self._cuts = []
        for bnd in range(L - 1):
            left = self.states & ((1 << (bnd + 1)) - 1)
            right = self.states >> (bnd + 1)
            ul, li = np.unique(left, return_inverse=True)
            ur, ri = np.unique(right, return_inverse=True)
            self._cuts.append((len(ul), len(ur), li, ri))

    def op(self, terms):
        """Sparse matrix of a term list (same format as the MPS model)."""
        import scipy.sparse as sp
        rows, cols, vals = [], [], []
        for coef, ops in terms:
            amp = np.full(self.D, complex(coef))
            new = self.states.copy()
            for site, o in ops:
                b = (new >> site) & 1
                if o == "n":
                    amp *= b
                elif o == "P":
                    amp *= 1 - b
                elif o == "Sp":
                    amp *= 1 - b; new = new | (1 << site)
                elif o == "Sm":
                    amp *= b; new = new & ~(1 << site)
            ok = np.nonzero(amp)[0]
            tgt = np.searchsorted(self.states, new[ok])
            good = (tgt < self.D)
            good[good] &= self.states[tgt[good]] == new[ok][good]
            rows.append(tgt[good]); cols.append(ok[good]); vals.append(amp[ok][good])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.D, self.D))

    def entropy_profile(self, psi):
        """von Neumann entropy (natural log) across every bond, and Schmidt rank of the central cut."""
        S, rank_mid = np.zeros(self.L - 1), 0
        for bnd, (dl, dr, li, ri) in enumerate(self._cuts):
            M = np.zeros((dl, dr), complex)
            M[li, ri] = psi
            sv = np.linalg.svd(M, compute_uv=False)
            p = sv**2
            p = p[p > 1e-15]
            p = p / p.sum()
            S[bnd] = -np.sum(p * np.log(p))
            if bnd == self.L // 2 - 1:
                rank_mid = int(np.sum(p > 1e-12))
        return S, rank_mid

    def measure(self, psi):
        F = abs(psi[self.z2]) ** 2
        nloc = np.abs(psi) ** 2 @ self.bits
        imb = (nloc @ self.sign_AB) / (self.L / 2)
        prof, rank = self.entropy_profile(psi)
        return F, imb, prof[self.L // 2 - 1], rank, prof


def terms_flip_only(L, which):
    return [(1.0, ops) for c, ops in terms_flip(L) if any(o == which for _, o in ops)]


def ed_run(model, L, tmax, dt, delta0=0.0, deltam=0.0, omega=1.0, n_meas=None,
           samples_per_period=15, verbose=True):
    """Exact evolution with the same observables and output format as run() (MPS)."""
    import scipy.linalg as la
    from scipy.sparse.linalg import expm_multiply
    ed = ED(L)
    psi = np.zeros(ed.D, complex)
    psi[ed.z2] = 1.0
    rec = dict(t=[], F=[], imb=[], S=[], chi=[], S_profile=[])
    t0 = time.time()

    def record(t):
        for k, v in zip(("t", "F", "imb", "S", "chi", "S_profile"), (t,) + ed.measure(psi)):
            rec[k].append(v)
        if verbose and len(rec["t"]) % 25 == 0:
            print(f"  [ED] t={t:8.2f}  F={rec['F'][-1]:.3e}  I={rec['imb'][-1]:+.3f}  "
                  f"S={rec['S'][-1]:.3f}  [{time.time()-t0:.0f}s]", flush=True)

    record(0.0)
    if model in ("pxp", "O2"):
        H = (ed.Sp + ed.Sm) if model == "pxp" else ((ed.C @ (ed.Sp - ed.Sm) - (ed.Sp - ed.Sm) @ ed.C) / 6)
        n_steps = int(round(tmax / dt))
        every = max(1, n_steps // (n_meas or n_steps))
        tau = every * dt
        if ed.D <= 4000:                                   # dense spectral propagation
            E, V = la.eigh(H.toarray())
            c0 = V.conj().T @ psi
            for k in range(1, n_steps // every + 1):
                psi = V @ (np.exp(-1j * E * k * tau) * c0)
                record(k * tau)
        else:                                              # Krylov
            for k in range(1, n_steps // every + 1):
                psi = expm_multiply(-1j * tau * H, psi)
                record(k * tau)
    elif model == "driven":
        n_res = int(np.round(delta0 / omega))
        delta = delta0 - n_res * omega
        theta = lambda s: n_res * omega * s + (deltam / omega) * np.sin(omega * s)
        T = 2 * np.pi / omega
        spp = samples_per_period
        n_per = spp * int(np.ceil(T / (spp * dt)))
        dt = T / n_per
        gens = []
        for k in range(n_per):
            a, b = magnus_coeffs(theta, k * dt, dt)
            gens.append((-1j * dt) * (a * ed.Sp + np.conj(a) * ed.Sm + b * ed.C + delta * ed.N))
        every = n_per // spp
        for step in range(int(round(tmax / dt))):
            psi = expm_multiply(gens[step % n_per], psi)
            if (step + 1) % every == 0:
                record((step + 1) * dt)
    else:
        raise ValueError(model)
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["f"] = -np.log(np.maximum(rec["F"], 1e-300)) / L
    if model == "driven":
        T = 2 * np.pi / omega
        rec["strobo"] = np.abs(rec["t"] - np.round(rec["t"] / T) * T) < 1e-6
    return rec


def ed_check(L=10):
    """Validation: local operator forms, ED driven integrator vs exact Floquet propagator, and
    MPS vs ED for fidelity and entanglement (central bond and full profile)."""
    ed = ED(L)
    O2_comm = (ed.C @ (ed.Sp - ed.Sm) - (ed.Sp - ed.Sm) @ ed.C) / 6
    dev = lambda A, B: abs(A - B).max() if hasattr(A - B, "toarray") else np.abs(A - B).max()
    print(f"ED check L={L} (OBC, D={ed.D}):")
    print(f"  PXP local form vs S+ + S-   : {dev(ed.op(terms_flip(L)), ed.Sp + ed.Sm):.1e}")
    print(f"  C   local form vs [S+,S-]   : {dev(ed.op(terms_C(L)), ed.C):.1e}")
    print(f"  O2  local form vs commutator: {dev(ed.op(terms_O2(L)), O2_comm):.1e}")

    # sanity of the ED entropy: product state and a random state (Page value)
    rng = np.random.default_rng(1)
    v = rng.normal(size=ed.D) + 1j * rng.normal(size=ed.D)
    v /= np.linalg.norm(v)
    print(f"  ED entropy: Z2 product state S_mid = {abs(ed.entropy_profile(np.eye(ed.D)[ed.z2])[0][L//2-1]):.1e}, "
          f"random constrained state S_mid = {ed.entropy_profile(v)[0][L//2-1]:.3f}")

    for name in ("pxp", "O2"):
        e = ed_run(name, L, 8.0, 0.05, n_meas=160, verbose=False)
        m = run(name, L, 8.0, 0.05, chi=64, n_meas=160, verbose=False)
        grid = e["t"]
        F_m = np.interp(grid, m["t"], m["F"])
        S_m = np.interp(grid, m["t"], m["S"])
        P_m = np.array([np.interp(grid, m["t"], m["S_profile"][:, b]) for b in range(L - 1)]).T
        print(f"  MPS vs ED, {name:3s} (t<=8): max|dF| = {np.abs(F_m - e['F']).max():.1e}, "
              f"max|dS_mid| = {np.abs(S_m - e['S']).max():.1e}, "
              f"max|dS| over all bonds = {np.abs(P_m - e['S_profile']).max():.1e}  "
              f"(max S_mid = {e['S'].max():.3f})")

    # driven: ED integrator vs exact Floquet propagator (lab frame), then MPS vs ED
    from pxp_floquet import floquet_unitary
    om, d0, dm = 3.0, 3.0, 11.4951
    T = 2 * np.pi / om
    m_max = 12
    U = floquet_unitary(dict(PXP=np.real((ed.Sp + ed.Sm).toarray()), n=ed.n), d0, dm, om)
    psi = np.zeros(ed.D, complex); psi[ed.z2] = 1
    F_ex, S_ex = [], []
    for _ in range(m_max + 1):
        F_ex.append(abs(psi[ed.z2]) ** 2)
        S_ex.append(ed.entropy_profile(psi)[0][L // 2 - 1])
        psi = U @ psi
    e = ed_run("driven", L, m_max * T, 0.02, d0, dm, om, verbose=False)
    es = e["strobo"]
    print(f"  ED driven (Magnus, dt=0.02) vs exact Floquet propagator, {m_max} periods: "
          f"max|dF| = {np.abs(e['F'][es] - F_ex).max():.1e}, max|dS_mid| = {np.abs(e['S'][es] - S_ex).max():.1e}")
    m = run("driven", L, m_max * T, 0.02, chi=64, delta0=d0, deltam=dm, omega=om, verbose=False)
    print(f"  MPS vs ED, driven ({m_max} periods, all recorded times): "
          f"max|dF| = {np.abs(m['F'] - e['F']).max():.1e}, max|dS_mid| = {np.abs(m['S'] - e['S']).max():.1e}, "
          f"max|dS| over all bonds = {np.abs(m['S_profile'] - e['S_profile']).max():.1e}")


def save(out, rec, a):
    np.savez(out, **{k: np.asarray(v) for k, v in rec.items()}, L=a.L, chi_max=a.chi, dt=a.dt,
             model=a.model, delta0=a.delta0, deltam=a.deltam, omega=a.omega)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ed", action="store_true", help="exact diagonalisation instead of MPS (L <~ 22)")
    ap.add_argument("--model", default="O2", choices=["pxp", "O2", "driven"])
    ap.add_argument("--L", type=int, default=40)
    ap.add_argument("--tmax", type=float, default=12.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--chi", type=int, default=128)
    ap.add_argument("--svd_min", type=float, default=1e-10)
    ap.add_argument("--delta0", type=float, default=3.0)
    ap.add_argument("--deltam", type=float, default=11.4951)
    ap.add_argument("--omega", type=float, default=3.0)
    ap.add_argument("--n_meas", type=int, default=None)
    ap.add_argument("--samples_per_period", type=int, default=15, help="driven model only")
    ap.add_argument("--method", default="hybrid", choices=["hybrid", "tdvp", "expmpo"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.check:
        ed_check()
    else:
        if a.ed:
            out = a.out or f"ed_{a.model}_L{a.L}_dt{a.dt}.npz"
            rec = ed_run(a.model, a.L, a.tmax, a.dt, a.delta0, a.deltam, a.omega, a.n_meas,
                         samples_per_period=a.samples_per_period)
            a.chi = 0                                     # marks ED in the output file
        else:
            out = a.out or f"mps_{a.model}_L{a.L}_chi{a.chi}_dt{a.dt}.npz"
            ckpt = lambda r: save(out.replace(".npz", "_partial.npz"),
                                  dict(r, f=-np.log(np.maximum(np.array(r["F"]), 1e-300)) / a.L), a)
            rec = run(a.model, a.L, a.tmax, a.dt, a.chi, a.svd_min, a.delta0, a.deltam, a.omega, a.n_meas,
                      method=a.method, checkpoint=ckpt, samples_per_period=a.samples_per_period)
        sel = rec["strobo"] if a.model == "driven" else slice(None)
        t_rev, f_rev = first_revival(rec["t"][sel], rec["f"][sel])
        save(out, rec, a)
        print(f"saved {out}; first revival: t={t_rev:.2f}, fidelity density f={f_rev:.5f}, "
              f"F=e^(-fL)={np.exp(-f_rev * a.L):.4f}; max central-bond entropy S={rec['S'].max():.3f}")
