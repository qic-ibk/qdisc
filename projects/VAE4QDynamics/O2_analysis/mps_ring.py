"""
MPS time evolution on PERIODIC rings (N = 50, 100, ...) for the Z2-revival scan (TeNPy).

Ring -> MPS mapping: folded order, MPS position p holds ring site
    fold^{-1}(p) = p/2 (p even),  N-1-(p-1)/2 (p odd),   i.e. 0, N-1, 1, N-2, 2, ...
so every ring term (range <= 5) stays local in the MPS (range <= 10). Each MPS bond cuts the
ring twice; the bond after MPS position N/2-1 separates a contiguous arc of N/2 ring sites
(sites N-N/4..N-1, 0..N/4-1) from the rest, i.e. exactly the half-ring bipartition of the ED code
(equivalent to sites 0..N/2-1 by a translation by an even number of sites, a symmetry of |Z2>).

Hamiltonians (ring, no boundary terms): PXP = S+ + S-, O2 = [[S+,S-],S+-S-]/6 in its local form,
and the drive in the co-rotating frame, H_I(t) = e^{i theta} S+ + e^{-i theta} S- + delta N, with the
same 4th-order Magnus step generator a S+ + a* S- + b C as mps_revivals.py.
Integrators (as in mps_revivals.py): static models = W^II warm-up (t <= 0.5, dt/5) + two-site TDVP;
driven = W^II exponentials of the T-periodic step generators (precomputed for one period).

Observables per record: F = |<Z2|psi>|^2, f = -ln F / N, S_half (half ring), S1_A / S1_B
(single-site entropies of ring sites 0 and 1, from the one-site reduced density matrices),
imbalance, bond dimension, trunc_err = accumulated discarded weight (sum of all truncations so far;
an error indicator). Calibrated against ED (PXP, N = 20, t <= 30, chi = 32 and 64): |dS_half| <~ 1e-2
while trunc_err <~ 3e-4; S1 and the imbalance stay within ~1e-3 up to trunc_err ~ 3e-3.
Same keys as scan_pbc.py (ED), so files can be mixed.

Usage (module): run_ring(model, N, tmax, dt, chi, ...) -> dict
Bond dimension: PXP is converged at chi = 64; O2 and the drive (S_{N/2} up to ~1.1) need chi >= 128
(O2, N = 50: f_rev -0.9% off at chi = 64, -0.13% at chi = 128).
CLI:  python mps_ring.py --model O2 --N 50 --tmax 7.6 --chi 128
      python mps_ring.py --model O2_tunable --w 0.5 0 --N 50 --tmax 8 --chi 128
      python mps_ring.py --check          # MPS vs sector ED at N = 20 (static) and N = 16 (driven)
      python mps_ring.py --check O2 --check_chi 64     # one case (run cases in parallel, ~0.5 h each)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one thread per run; several runs in parallel scale better
import argparse
import time
import numpy as np

import mps_revivals as mr
from tenpy.networks.mps import MPS
from tenpy.algorithms.tdvp import TwoSiteTDVPEngine


# ----------------------------------------------------------------------------
# folded ordering and ring term lists (lattice indices mod N, mapped to MPS positions)
# ----------------------------------------------------------------------------
def fold_map(N):
    """mps position of each ring site, and ring site of each mps position."""
    order = []
    lo, hi = 0, N - 1
    while lo <= hi:
        order.append(lo)
        if hi != lo:
            order.append(hi)
        lo, hi = lo + 1, hi - 1
    site_of_pos = np.array(order)
    pos_of_site = np.empty(N, int)
    pos_of_site[site_of_pos] = np.arange(N)
    return pos_of_site, site_of_pos


def _ring(N, pos, pattern, coef):
    ops = [(int(pos[s % N]), o) for s, o in pattern]
    assert len({p for p, _ in ops}) == len(ops), "pattern wraps onto itself (N too small)"
    return (coef, sorted(ops))


def ring_terms_flip(N, pos, phase=1.0):
    T = []
    for k in range(N):
        T.append(_ring(N, pos, [(k - 1, "P"), (k, "Sp"), (k + 1, "P")], phase))
        T.append(_ring(N, pos, [(k - 1, "P"), (k, "Sm"), (k + 1, "P")], np.conj(phase)))
    return T


def ring_terms_C(N, pos, coef=1.0):
    T = []
    for j in range(N):
        T.append(_ring(N, pos, [(j - 1, "P"), (j, "n"), (j + 1, "P")], coef))
        T.append(_ring(N, pos, [(j - 1, "P"), (j, "P"), (j + 1, "P")], -coef))
        T.append(_ring(N, pos, [(j - 1, "P"), (j, "Sp"), (j + 1, "Sm"), (j + 2, "P")], coef))
        T.append(_ring(N, pos, [(j - 1, "P"), (j, "Sm"), (j + 1, "Sp"), (j + 2, "P")], coef))
    return T


def ring_terms_O2(N, pos, coef=1.0):
    """O2 = sum_k (s+_k + s-_k)(1 + P_{k-2} + P_{k+2})/3 - (1/3) sum_k (P s+ s- s+ P + h.c.)."""
    T = []
    for k in range(N):
        for f in ("Sp", "Sm"):
            core = [(k - 1, "P"), (k, f), (k + 1, "P")]
            T.append(_ring(N, pos, core, coef / 3))
            T.append(_ring(N, pos, core + [(k - 2, "P")], coef / 3))
            T.append(_ring(N, pos, core + [(k + 2, "P")], coef / 3))
        T.append(_ring(N, pos, [(k - 1, "P"), (k, "Sp"), (k + 1, "Sm"), (k + 2, "Sp"), (k + 3, "P")], -coef / 3))
        T.append(_ring(N, pos, [(k - 1, "P"), (k, "Sm"), (k + 1, "Sp"), (k + 2, "Sm"), (k + 3, "P")], -coef / 3))
    return T


def ring_terms_O2_tunable(N, pos, w1, w2, coef=1.0):
    """sum_k PXP_k (1 - w1 (n_{k-2} + n_{k+2})) - w2 sum_k (P s+ s- s+ P + h.c.), written with the projectors
    P = 1 - n:  PXP_k [(1 - 2 w1) + w1 P_{k-2} + w1 P_{k+2}].  w1 = w2 = 1/3 is ring_terms_O2."""
    T = []
    for k in range(N):
        for f in ("Sp", "Sm"):
            core = [(k - 1, "P"), (k, f), (k + 1, "P")]
            if 1 - 2 * w1 != 0:
                T.append(_ring(N, pos, core, coef * (1 - 2 * w1)))
            if w1 != 0:
                T.append(_ring(N, pos, core + [(k - 2, "P")], coef * w1))
                T.append(_ring(N, pos, core + [(k + 2, "P")], coef * w1))
        if w2 != 0:
            T.append(_ring(N, pos, [(k - 1, "P"), (k, "Sp"), (k + 1, "Sm"), (k + 2, "Sp"), (k + 3, "P")], -coef * w2))
            T.append(_ring(N, pos, [(k - 1, "P"), (k, "Sm"), (k + 1, "Sp"), (k + 2, "Sm"), (k + 3, "P")], -coef * w2))
    return T


def ring_terms_N(N, pos, coef):
    return [(coef, [(int(pos[k]), "n")]) for k in range(N)] if coef != 0 else []


# ----------------------------------------------------------------------------
# observables
# ----------------------------------------------------------------------------
class RingMPSObservables:
    def __init__(self, N, sites, pos, site_of_pos):
        self.N, self.pos, self.sop = N, pos, site_of_pos
        labels = ["r" if self.sop[p] % 2 == 0 else "g" for p in range(N)]
        self.z2 = MPS.from_product_state(sites, labels, bc="finite", unit_cell_width=N)
        self.sign = np.where(np.arange(N) % 2 == 0, 1.0, -1.0)

    @staticmethod
    def _S(rho):
        lam = np.clip(np.linalg.eigvalsh(rho), 1e-300, None)
        lam = lam[lam > 1e-15]
        return float(-np.sum(lam * np.log(lam)))

    def __call__(self, psi):
        N = self.N
        F = abs(self.z2.overlap(psi)) ** 2
        n_pos = np.real(psi.expectation_value("n"))
        n_site = n_pos[self.pos]                              # ring-site order
        imb = float(n_site @ self.sign / (N / 2))
        S_half = float(psi.entanglement_entropy()[N // 2 - 1])
        s1 = [self._S(psi.get_rho_segment([int(self.pos[j])]).to_ndarray()) for j in (0, 1)]
        return F, S_half, s1[0], s1[1], imb, max(psi.chi)


# ----------------------------------------------------------------------------
# evolution
# ----------------------------------------------------------------------------
def run_ring(model, N, tmax, dt, chi, svd_min=1e-8, alpha=None, omega=3.0, n_res=1,
             t_warm=0.5, n_meas=None, samples_per_period=15, verbose=True, checkpoint=None, w=None):
    """model: 'pxp', 'O2', 'O2_tunable' (weights w = (w1, w2)) or 'driven'."""
    from scipy.special import jn_zeros
    alpha = jn_zeros(1, 1)[0] if alpha is None else alpha
    pos, sop = fold_map(N)
    sites = [mr.rydberg_site() for _ in range(N)]
    obs = RingMPSObservables(N, sites, pos, sop)
    psi = obs.z2.copy()
    trunc = dict(chi_max=chi, svd_min=svd_min)
    rec = {k: [] for k in ("t", "F", "S_half", "S1_A", "S1_B", "imb", "chi", "trunc_err")}
    t0 = time.time()
    err = [0.0]          # accumulated discarded weight (sum over all truncations), W^II part

    def apply(Us):
        for U in Us:
            e = U.apply(psi, dict(compression_method="zip_up", trunc_params=trunc))
            err[0] += float(e.eps) if e is not None else 0.0

    def record(t, extra_err=0.0):
        vals = obs(psi)
        for k, v in zip(("t", "F", "S_half", "S1_A", "S1_B", "imb", "chi", "trunc_err"),
                        (t,) + vals + (err[0] + extra_err,)):
            rec[k].append(v)
        if checkpoint is not None and len(rec["t"]) % 20 == 0:
            checkpoint(rec)
        if verbose and len(rec["t"]) % 10 == 0:
            print(f"  [ring MPS N={N} chi={chi}] t={t:9.2f} F={vals[0]:.3e} S_half={vals[1]:.3f} "
                  f"chi={vals[5]} [{time.time()-t0:.0f}s]", flush=True)

    record(0.0)
    if model in ("pxp", "O2", "O2_tunable"):
        terms = (ring_terms_flip(N, pos) if model == "pxp" else ring_terms_O2(N, pos) if model == "O2"
                 else ring_terms_O2_tunable(N, pos, *w))
        M = mr.build_model(N, terms)
        n_steps = int(round(tmax / dt))
        every = max(1, n_steps // (n_meas or n_steps))
        dtw = dt / 5
        Us = mr.expmpo_step_mpos(M.H_MPO, dtw)
        t, k = 0.0, 0
        every_w = max(1, int(round(every * dt / dtw)))
        while t < min(t_warm, tmax) - 1e-12:
            apply(Us)
            t += dtw; k += 1
            if k % every_w == 0:
                record(t)
        if t < tmax - 1e-12:
            eng = TwoSiteTDVPEngine(psi, M, dict(dt=dt, N_steps=every, trunc_params=trunc))
            while t < tmax - 1e-9:
                eng.run()
                t += every * dt
                record(t, float(eng.trunc_err.eps))
        T = None
    elif model == "driven":
        theta = lambda s: n_res * omega * s + alpha * np.sin(omega * s)
        T = 2 * np.pi / omega
        spp = samples_per_period
        n_per = spp * int(np.ceil(T / (spp * dt)))
        dt = T / n_per
        steps = []
        for k in range(n_per):
            a, b = mr.magnus_coeffs(theta, k * dt, dt)
            M = mr.build_model(N, ring_terms_flip(N, pos, a) + ring_terms_C(N, pos, b))
            steps.append(mr.expmpo_step_mpos(M.H_MPO, dt))
        every = n_per // spp
        for step in range(int(round(tmax / dt))):
            apply(steps[step % n_per])
            if (step + 1) % every == 0:
                record((step + 1) * dt)
    else:
        raise ValueError(model)
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["f"] = -np.log(np.maximum(rec["F"], 1e-300)) / N
    if T is not None:
        rec["strobo"] = np.abs(rec["t"] - np.round(rec["t"] / T) * T) < 1e-6
    rec["T"] = T if T is not None else np.nan
    return rec


def revival_summary(rec, N, driven):
    """Static: parabolic refinement of f. Driven: F_strobo = largest stroboscopic F at the first
    stroboscopic revival; F_rev = parabola through ln F at the three stroboscopic points around
    it (approximates the Floquet-Hamiltonian interpolation used by the ED code)."""
    if not driven:
        t_rev, f_rev = mr.first_revival(rec["t"], rec["f"], refine=True)
        return t_rev, np.exp(-f_rev * N), np.nan
    s = rec["strobo"]
    t_s, f_s = rec["t"][s], rec["f"][s]
    t_raw, f_raw = mr.first_revival(t_s, f_s, refine=False)
    t_rev, f_rev = mr.first_revival(t_s, f_s, refine=True)
    return t_rev, np.exp(-f_rev * N), np.exp(-f_raw * N)


# ----------------------------------------------------------------------------
# validation against sector ED
# ----------------------------------------------------------------------------
CHECK_CASES = {"pxp": ("pxp", 20, 6.0, None), "O2": ("O2", 20, 7.6, None),
               "driven": ("driven", 16, 6 * 2 * np.pi / 3, 3.0)}


def check(models=("pxp", "O2", "driven"), chis=(64, 128)):
    import tempfile
    import scan_pbc
    tmpdir = tempfile.mkdtemp(prefix="ringcheck_")
    for model, N, tmax, om in (CHECK_CASES[m] for m in models):
        ed = scan_pbc.run_one(dict(model=model, L=N, omega=om or 0.0, tmax=tmax, n_rev=3, n_pts=400,
                                   outdir=tmpdir, alpha=scan_pbc.J11))
        e = np.load(ed["file"])
        for chi in chis:
            m = run_ring(model, N, tmax, 0.1 if model != "driven" else 0.02, chi, omega=om or 3.0, verbose=False)
            if model == "driven":
                grid = m["t"][m["strobo"]]
                pick = lambda key: m[key][m["strobo"]]
            else:
                grid = m["t"]
                pick = lambda key: m[key]
            dev = {k: np.max(np.abs(pick(k) - np.interp(grid, e["t"], e[k]))) for k in ("F", "S_half", "S1_A", "S1_B")}
            print(f"{model:6s} N={N} chi={chi:3d}: max|dF|={dev['F']:.1e} max|dS_half|={dev['S_half']:.1e} "
                  f"max|dS1_A|={dev['S1_A']:.1e} max|dS1_B|={dev['S1_B']:.1e}  (max chi used {int(m['chi'].max())})",
                  flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", nargs="*", default=None, choices=["pxp", "O2", "driven"],
                    help="validate against ring ED (all three cases if no model is given)")
    ap.add_argument("--check_chi", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--model", default="O2", choices=["pxp", "O2", "O2_tunable", "driven"])
    ap.add_argument("--w", type=float, nargs=2, default=[1 / 3, 1 / 3], metavar=("W1", "W2"),
                    help="weights of O2_tunable")
    ap.add_argument("--N", type=int, default=50)
    ap.add_argument("--tmax", type=float, default=7.6)
    ap.add_argument("--dt", type=float, default=None, help="default 0.1 (static) / 0.02 (driven)")
    ap.add_argument("--chi", type=int, default=128)
    ap.add_argument("--svd_min", type=float, default=1e-8)
    ap.add_argument("--omega", type=float, default=3.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.check is not None:
        check(a.check or ("pxp", "O2", "driven"), a.check_chi)
    else:
        dt = a.dt or (0.02 if a.model == "driven" else 0.1)
        suffix = (f"_w{a.omega:g}" if a.model == "driven" else
                  f"_w1_{a.w[0]:.4g}_w2_{a.w[1]:.4g}" if a.model == "O2_tunable" else "")
        out = a.out or f"ringmps_{a.model}{suffix}_N{a.N}_chi{a.chi}.npz"
        rec = run_ring(a.model, a.N, a.tmax, dt, a.chi, a.svd_min, omega=a.omega, w=tuple(a.w))
        t_rev, F_rev, F_s = revival_summary(rec, a.N, a.model == "driven")
        np.savez(out, **rec, model=a.model, L=a.N, omega=a.omega if a.model == "driven" else np.nan,
                 w1=a.w[0] if a.model == "O2_tunable" else np.nan, w2=a.w[1] if a.model == "O2_tunable" else np.nan,
                 chi_max=a.chi, dt=dt, t_rev=t_rev, F_rev=F_rev, F_rev_strobo=F_s)
        print(f"saved {out}: t_rev={t_rev:.3f} F_rev={F_rev:.5f} f_rev={-np.log(F_rev)/a.N:.6f} max chi={int(rec['chi'].max())}")