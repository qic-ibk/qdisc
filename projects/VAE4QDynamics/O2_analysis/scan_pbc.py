"""
Z2-revival scan on periodic rings (exact diagonalisation in the symmetry sectors of |Z2>):
static PXP, static O2, and the exact drive on the n = 1 line at the first zero of J1
(Delta0 = omega, Deltam = alpha*omega, alpha = j_{1,1}) for several omega and ring sizes N.

Why ED with PBC: |Z2> lives in the sectors (k=0, I=+) and (k=pi, I=-) (dims 455/426 at N=20,
2359/2286 at N=24), and with periodic boundaries the fidelity density f = -ln F/N has no edge
term, so it converges almost immediately in N (PXP: f = 0.01400 already at N = 12). For the
drive, one exact Floquet operator U(T) per (omega, N) gives the stroboscopic state at ANY time
t = mT at no extra cost (U^m from its eigenmodes), so long windows (t ~ 2650) are free.

Observables (stroboscopic times t = mT for the drive; uniform grid for static models), saved
per run in <outdir>/<model>[_w<omega>]_N<N>.npz:
  F      Z2 fidelity |<Z2|psi(t)>|^2;   f = -ln F / N
  S_half von Neumann entropy (natural log) of half the ring (sites 0..N/2-1), i.e. two cuts
  S1_A, S1_B  single-site entanglement entropy of site 0 (sublattice A, initially excited) and
         site 1 (B): S(rho_j), rho_j = [[1-<n>, <s->],[<s+>, <n>]] (all A sites are equivalent,
         all B sites too, by translation by two sites)
  imb    staggered imbalance (N_A - N_B)/(N/2)
Revival summary (<outdir>/summary.npz and printed table):
  t_rev, F_rev  first revival from the Floquet-Hamiltonian interpolation e^{-i eps t} between
                stroboscopic times (micromotion excluded)
  F_rev_strobo  largest stroboscopic F(mT) within one period of t_rev (directly observable)
  f_rev         -ln F_rev / N
All observables are frame independent (the co-rotating frame differs by single-site phases).

Large rings (MPS): --mps_sizes 50 100 adds ring-MPS runs (mps_ring.py: folded ordering, two-site
TDVP for PXP/O2, W^II Magnus steps for the drive) with the same observables and output format
(<model>[_w<omega>]_N<N>_mps_chi<chi>.npz). Defaults chi = 128, svd_min = 1e-8, dt = 0.1 (static) /
T/105 (driven). Validation (`python mps_ring.py --check` and chi scans): PXP is converged at
chi = 64 (f_rev identical to 6 digits for chi = 64, 128 at N = 50); O2 and the drive reach
S_{N/2} ~ 1.1 and need chi >= 128 (O2, N = 50: f_rev error -0.9% at chi = 64, -0.13% at chi = 128).
At N = 100 repeat O2 with --mps_chi 192 to confirm.
Window: --mps_n_rev (default 1.15) times the expected first revival, i.e. just past it; the
entropy plots over 3 t_rev need --mps_n_rev 3.2 (about three times the cost).
Measured cost on one core to the first revival, N = 50: PXP 15 min (chi 64) / 1 h (chi 128),
O2 35 min (chi 64) / 2.1 h (chi 128); N = 100 roughly doubles it (PXP chi 64: 35 min). The drive at
omega = 3 needs ~3200 W^II steps of ~60 s each at N = 50, chi = 128 (~2 core-days; on a cluster node
use threaded BLAS for a single run: OMP_NUM_THREADS=16 python scan_pbc.py --workers 1 ...). At larger omega the window grows
as omega^2 and the step count per period as omega: cost ~ omega^3. --mps_omegas restricts (default 3).

Time windows: each ED run samples n_pts points on its revival window [0, n_rev t_rev] (or --tmax) and,
with --t_plot, n_pts more on [0, t_plot] (common plotting window, free for ED). f_rev, t_rev and
F_rev_strobo come from the spectrum and never depend on the window. MPS windows: max(mps_n_rev t_rev,
mps_t_plot); the MPS cost is linear in the window, and late-time accuracy is limited by the entanglement
growth: each run records trunc_err (accumulated discarded weight) to check it.
One pass, no re-runs; ED jobs run first; results are printed and merged into summary.npz as they finish.
From a notebook: import scan_pbc; scan_pbc.scan(SimpleNamespace(...)) (see drivenPXP_ED_MPS.ipynb).

Usage
  python scan_pbc.py                                     # defaults below (~15 min on 2 cores, N<=22)
  python scan_pbc.py --sizes 14 18 22 --t_plot 100       # revival windows + a common [0, 100] window
  python scan_pbc.py --mps_sizes 50 100 --mps_models pxp O2   # adds ring MPS (hours)
  python scan_pbc.py --sizes --no_static --mps_sizes 50 --mps_models O2 --mps_chi 192   # chi check only
  python scan_pbc.py --sizes 12 14 16 18 20 22 24        # N = 24 costs ~15 min per omega
  python scan_pbc.py --omegas 3 6 --tmax 80 260          # explicit windows instead of --n_rev
  python scan_pbc.py --sizes 14 18 22 --omegas --static_models O2_tunable --w_pairs 0.3333,0.3333 0.5,0 0,0.5
                                                         # O2 with tunable weights w1 (PXP n n), w2 (3-site)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.linalg as la
from scipy.special import jn_zeros

J11 = jn_zeros(1, 1)[0]


# ----------------------------------------------------------------------------
# Real-space observables on the ring from a state in the full constrained basis
# ----------------------------------------------------------------------------
class RingObservables:
    def __init__(self, states, L):
        self.L = L
        states = np.asarray(states, dtype=np.int64)
        half = L // 2
        ul, self.li = np.unique(states & ((1 << half) - 1), return_inverse=True)
        ur, self.ri = np.unique(states >> half, return_inverse=True)
        self.shape = (len(ul), len(ur))
        self.bits = ((states[:, None] >> np.arange(L)) & 1).astype(float)
        self.sign = np.where(np.arange(L) % 2 == 0, 1.0, -1.0)
        index = {int(s): i for i, s in enumerate(states)}
        self.flip = {}
        for j in (0, 1):     # pairs (s with site j empty, s with site j excited) inside the space
            src, dst = [], []
            for i, s in enumerate(states):
                if not (s >> j) & 1:
                    t = int(s | (1 << j))
                    if t in index:
                        src.append(i); dst.append(index[t])
            self.flip[j] = (np.array(src), np.array(dst))

    def half_entropy(self, psi):
        M = np.zeros(self.shape, complex)
        M[self.li, self.ri] = psi
        p = np.linalg.svd(M, compute_uv=False) ** 2
        p = p[p > 1e-15] / p.sum()
        return float(-np.sum(p * np.log(p)))

    def site_entropy(self, psi, j):
        prob = np.abs(psi) ** 2
        p1 = prob @ self.bits[:, j]
        src, dst = self.flip[j]
        c = np.sum(psi[src] * np.conj(psi[dst]))            # <0|rho_j|1>
        r = np.sqrt((1 - 2 * p1) ** 2 + 4 * abs(c) ** 2)
        lam = np.clip(np.array([(1 + r) / 2, (1 - r) / 2]), 1e-300, None)
        return float(-np.sum(lam * np.log(lam)))

    def imbalance(self, psi):
        return float((np.abs(psi) ** 2 @ self.bits) @ self.sign / (self.L / 2))

    def all(self, psi):
        return self.half_entropy(psi), self.site_entropy(psi, 0), self.site_entropy(psi, 1), self.imbalance(psi)


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------
def run_one(cfg):
    from pxp_floquet import z2_sectors, floquet_spectrum, first_revival, z2_fidelity
    from vanvleck import O2, O2_tunable
    model, L, om, tmax, n_rev, n_pts, outdir, alpha = (cfg[k] for k in
        ("model", "L", "omega", "tmax", "n_rev", "n_pts", "outdir", "alpha"))
    w1, w2 = cfg.get("w", (np.nan, np.nan))
    t0 = time.time()
    secs = z2_sectors(L)
    obs = RingObservables(secs[0]["states"], L)
    if model == "driven":
        spec = floquet_spectrum(secs, om, alpha * om, om)
        T = 2 * np.pi / om
    else:
        Hs = [s["PXP"] if model == "pxp" else O2(s) if model == "O2" else O2_tunable(s, w1, w2) for s in secs]
        eig = [la.eigh(H) for H in Hs]
        spec = [dict(eps=E, ov=np.abs(V.conj().T @ s["z"]) ** 2, modes=V) for (E, V), s in zip(eig, secs)]
        T = None
    t_rev, F_rev = first_revival(spec)        # from the spectrum: independent of the time grid
    if tmax is None:
        # no revival (possible for O2_tunable far from O2): fall back to the O2 revival time
        tmax = n_rev * (t_rev if np.isfinite(t_rev) else 6.867)
    # time grid = union of n_pts points on [0, tmax] (revival window, default n_rev * t_rev) and,
    # if cfg["t_plot"] > 0, n_pts points on [0, t_plot] (common plotting window); stroboscopic for the drive
    t_plot = cfg.get("t_plot") or 0.0
    grids = [np.linspace(0, tmax, n_pts)] + ([np.linspace(0, t_plot, n_pts)] if t_plot > 0 else [])
    if T is None:
        times = np.unique(np.concatenate(grids))
        F_strobo = np.nan
    else:
        m = np.unique(np.concatenate([np.round(g / T) for g in grids]).astype(int))
        times = m * T
        mm = np.arange(max(0, int(t_rev / T) - 1), int(t_rev / T) + 3)
        F_strobo = float(z2_fidelity(spec, mm * T).max())
    c0 = [r["modes"].conj().T @ s["z"] for r, s in zip(spec, secs)]
    rec = {k: [] for k in ("F", "S_half", "S1_A", "S1_B", "imb")}
    for t in times:
        psi = sum(s["P"] @ (r["modes"] @ (np.exp(-1j * r["eps"] * t) * c)) for s, r, c in zip(secs, spec, c0))
        rec["F"].append(abs(psi @ np.conj(sum(s["P"] @ s["z"] for s in secs))) ** 2)
        for k, v in zip(("S_half", "S1_A", "S1_B", "imb"), obs.all(psi)):
            rec[k].append(v)
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["f"] = -np.log(np.maximum(rec["F"], 1e-300)) / L
    out = os.path.join(outdir, f"{run_tag(model, om, w1, w2)}_N{L}.npz")
    np.savez(out, t=times, **rec, model=model, L=L, omega=om if om else np.nan, alpha=alpha, w1=w1, w2=w2,
             t_rev=t_rev, F_rev=F_rev, F_rev_strobo=F_strobo, T=T if T else np.nan)
    return dict(model=model, L=L, omega=om if om else np.nan, w1=w1, w2=w2, t_rev=t_rev, F_rev=F_rev,
                f_rev=-np.log(F_rev) / L, F_rev_strobo=F_strobo, seconds=time.time() - t0, file=out)


def run_tag(model, om=np.nan, w1=np.nan, w2=np.nan):
    """File tag: pxp, O2, driven_w<omega>, O2tun_w1_<w1>_w2_<w2>."""
    if model == "driven":
        return f"driven_w{om:g}"
    if model == "O2_tunable":
        return f"O2tun_w1_{w1:.4g}_w2_{w2:.4g}"
    return model


def _ed_t_rev(model, w1, w2, L=16):
    """First revival from a small ring (ED, ~1 s): window estimate for the MPS runs of O2_tunable."""
    from pxp_floquet import z2_sectors, first_revival
    from vanvleck import O2_tunable
    secs = z2_sectors(L)
    spec = []
    for s in secs:
        E, V = la.eigh(O2_tunable(s, w1, w2))
        spec.append(dict(eps=E, ov=np.abs(V.T @ s["z"]) ** 2))
    t = first_revival(spec)[0]
    return t if np.isfinite(t) else 6.867


def run_mps_one(cfg):
    """Ring MPS run (mps_ring.py) with the same output format as run_one."""
    import mps_ring
    model, L, om, chi = cfg["model"], cfg["L"], cfg["omega"], cfg["chi"]
    w1, w2 = cfg.get("w", (np.nan, np.nan))
    t0 = time.time()
    # first-revival estimates (ring ED): PXP 4.786, O2 6.867, drive 6.867 omega^2/g2 + 6.5 (within 0.3%);
    # O2_tunable: from a 16-site ring
    if model == "O2_tunable":
        t_est = _ed_t_rev(model, w1, w2)
    else:
        t_est = {"pxp": 4.786, "O2": 6.867}.get(model, 6.867 * om ** 2 / 1.07279 + 6.5)
    # window: just past the first revival (needed for f_rev), extended to t_plot if that is longer
    tmax = cfg["tmax"] or max(cfg["n_rev_mps"] * t_est, cfg.get("t_plot") or 0.0)
    dt = 0.02 if model == "driven" else 0.1
    out = os.path.join(cfg["outdir"], f"{run_tag(model, om, w1, w2)}_N{L}_mps_chi{chi}.npz")
    ck = lambda r: np.savez(out.replace(".npz", "_partial.npz"), **{k: np.asarray(v) for k, v in r.items()})
    rec = mps_ring.run_ring(model, L, tmax, dt, chi, cfg["svd_min"], alpha=cfg["alpha"],
                            omega=om if model == "driven" else 3.0, verbose=False, checkpoint=ck,
                            w=(w1, w2) if model == "O2_tunable" else None)
    t_rev, F_rev, F_s = mps_ring.revival_summary(rec, L, model == "driven")
    np.savez(out, **rec, model=model, L=L, omega=om if model == "driven" else np.nan, alpha=cfg["alpha"],
             w1=w1, w2=w2, chi_max=chi, dt=dt, t_rev=t_rev, F_rev=F_rev, F_rev_strobo=F_s)
    return dict(model=model, L=L, omega=om if model == "driven" else np.nan, w1=w1, w2=w2, t_rev=t_rev, F_rev=F_rev,
                f_rev=-np.log(F_rev) / L, F_rev_strobo=F_s, seconds=time.time() - t0, file=out,
                method=f"MPS{chi}")


# ----------------------------------------------------------------------------
# Scan driver (CLI below, or from a notebook: scan_pbc.scan(SimpleNamespace(...)))
# ----------------------------------------------------------------------------
DEFAULTS = dict(sizes=[12, 14, 16, 18, 20, 22], omegas=[3, 4.5, 6, 9, 13.5, 20], tmax=None, n_rev=3.0,
                n_pts=600, t_plot=0.0, alpha=J11, no_static=False, static_models=["pxp", "O2"],
                w_pairs=[(1 / 3, 1 / 3)], mps_sizes=[],
                mps_models=["pxp", "O2", "driven"], mps_omegas=[3.0], mps_chi=128, mps_svd_min=1e-8,
                mps_n_rev=1.15, mps_t_plot=0.0, workers=None, threads=None, mps_workers=None, mps_threads=None,
                outdir="scan_pbc_runs")


def _init_worker(n_threads):
    """Limit BLAS threads inside each worker. Environment variables set after numpy was imported have
    no effect (and forked workers inherit the parent's BLAS pool), so use threadpoolctl at run time."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(n_threads)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n_threads)
    except ImportError:
        pass


def _ident(r):
    num = lambda x: round(float(np.nan_to_num(x)), 6)
    return (str(r["model"]), int(r["L"]), num(r["omega"]), str(r["method"]), num(r.get("w1", np.nan)),
            num(r.get("w2", np.nan)))


def _merge_summary(sfile, res):
    """Merge into an existing summary.npz; entries with the same (model, N, omega, method, w1, w2) are replaced."""
    keys = ("model", "L", "omega", "w1", "w2", "t_rev", "F_rev", "f_rev", "F_rev_strobo", "method")
    default = {"method": "ED", "w1": np.nan, "w2": np.nan}
    old = []
    if os.path.exists(sfile):
        z = np.load(sfile, allow_pickle=True)
        old = [{k: (z[k][i] if k in z.files else default[k]) for k in keys} for i in range(len(z["model"]))]
    res = [{**default, **r} for r in res]
    new_ids = {_ident(r) for r in res}
    allres = [r for r in old if _ident(r) not in new_ids] + list(res)
    allres.sort(key=lambda r: (str(r["model"]), float(np.nan_to_num(r["omega"])), int(r["L"]), str(r["method"])))
    np.savez(sfile, **{k: np.array([r[k] for r in allres]) for k in keys})


def scan(a):
    """Run the scan. `a` is an argparse/SimpleNamespace; missing fields take DEFAULTS.
    ED and MPS jobs run in one pass (no re-runs): the ED window is the union of the revival window
    and [0, t_plot]; the MPS window is max(mps_n_rev * t_rev_expected, mps_t_plot).
    Results are printed and merged into <outdir>/summary.npz as each job finishes."""
    from concurrent.futures import as_completed
    a = argparse.Namespace(**{**DEFAULTS, **vars(a)})
    if any(L % 2 for L in list(a.sizes) + list(a.mps_sizes)):
        raise ValueError("ring sizes must be even (Z2 state)")
    if a.tmax is not None and len(a.tmax) != len(a.omegas):
        raise ValueError("give one tmax per omega (or none)")
    os.makedirs(a.outdir, exist_ok=True)
    tm = dict(zip(a.omegas, a.tmax)) if a.tmax else {}
    base = dict(n_rev=a.n_rev, n_pts=a.n_pts, outdir=a.outdir, alpha=a.alpha)
    cfgs = [dict(base, model="driven", L=L, omega=om, tmax=tm.get(om), t_plot=a.t_plot)
            for L in a.sizes for om in a.omegas]
    if not a.no_static:
        cfgs += [dict(base, model=mdl, L=L, omega=0.0, tmax=None, t_plot=a.t_plot, w=w)
                 for L in a.sizes for mdl in a.static_models
                 for w in (a.w_pairs if mdl == "O2_tunable" else [(np.nan, np.nan)])]
    cfgs.sort(key=lambda c: -c["L"])                      # largest (slowest) first
    mps_cfgs = [dict(base, model=mdl, L=L, omega=om, tmax=None, t_plot=a.mps_t_plot, chi=a.mps_chi,
                     svd_min=a.mps_svd_min, n_rev_mps=a.mps_n_rev, w=w)
                for L in a.mps_sizes for mdl in a.mps_models
                for om in (a.mps_omegas if mdl == "driven" else [0.0])
                for w in (a.w_pairs if mdl == "O2_tunable" else [(np.nan, np.nan)])]
    sfile = os.path.join(a.outdir, "summary.npz")
    head = f"{'model':>22s} {'omega':>6s} {'N':>3s} {'method':>7s} {'t_rev':>9s} {'F_rev':>7s} {'F_strobo':>8s} {'f_rev':>8s} {'s':>7s}"
    ncpu = os.cpu_count() or 2
    t0, res = time.time(), []
    # two phases with their own pools: ED = many short jobs (1 BLAS thread each); MPS = few long jobs,
    # all started at once, the cores shared between them
    phases = [("ED", run_one, cfgs, a.workers or min(len(cfgs), max(1, ncpu // 2)), a.threads or 1),
              ("MPS", run_mps_one, mps_cfgs, a.mps_workers or len(mps_cfgs),
               a.mps_threads or max(1, (ncpu // 2) // max(1, len(mps_cfgs))))]
    for name, fn, jobs, workers, threads in phases:
        if not jobs:
            continue
        print(f"{name}: {len(jobs)} jobs on {workers} workers x {threads} BLAS threads", flush=True)
        print(head, flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,)) as ex:
            futs = [ex.submit(fn, c) for c in jobs]
            for fu in as_completed(futs):
                r = fu.result()
                r.setdefault("method", "ED")
                res.append(r)
                lab = run_tag(r["model"], r["omega"], r.get("w1", np.nan), r.get("w2", np.nan))
                print(f"{lab:>22s} {r['omega']:6g} {r['L']:3d} {r['method']:>7s} {r['t_rev']:9.2f} "
                      f"{r['F_rev']:7.4f} {r['F_rev_strobo']:8.4f} {r['f_rev']:8.5f} {r['seconds']:7.0f}"
                      f"   [{time.time()-t0:.0f}s]", flush=True)
                _merge_summary(sfile, [r])                 # incremental: nothing is lost if a later job fails
    print(f"total wall time {time.time()-t0:.0f}s; summary merged into {sfile}")
    return sorted(res, key=lambda r: (r["model"], float(np.nan_to_num(r["omega"])), r["L"], r["method"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    D = DEFAULTS
    ap.add_argument("--sizes", type=int, nargs="*", default=D["sizes"])
    ap.add_argument("--omegas", type=float, nargs="*", default=D["omegas"], help="drive frequencies (none: no drive runs)")
    ap.add_argument("--tmax", type=float, nargs="+", default=None,
                    help="one revival window per omega (default: n_rev * t_rev of each run)")
    ap.add_argument("--n_rev", type=float, default=D["n_rev"])
    ap.add_argument("--n_pts", type=int, default=D["n_pts"], help="time samples per window")
    ap.add_argument("--t_plot", type=float, default=D["t_plot"],
                    help="ED: also sample [0, t_plot] with n_pts points (common plotting window); free")
    ap.add_argument("--alpha", type=float, default=D["alpha"], help="Deltam/omega (default j_{1,1})")
    ap.add_argument("--no_static", action="store_true", help="skip the static (non-driven) runs")
    ap.add_argument("--static_models", nargs="+", default=D["static_models"], choices=["pxp", "O2", "O2_tunable"])
    ap.add_argument("--w_pairs", nargs="+", default=None, metavar="W1,W2",
                    help="weights of O2_tunable, e.g. --w_pairs 0.3333,0.3333 0.5,0 (default 1/3,1/3)")
    ap.add_argument("--mps_sizes", type=int, nargs="*", default=D["mps_sizes"], help="ring sizes for MPS (e.g. 50 100)")
    ap.add_argument("--mps_models", nargs="+", default=D["mps_models"])
    ap.add_argument("--mps_omegas", type=float, nargs="+", default=D["mps_omegas"])
    ap.add_argument("--mps_chi", type=int, default=D["mps_chi"])
    ap.add_argument("--mps_svd_min", type=float, default=D["mps_svd_min"])
    ap.add_argument("--mps_n_rev", type=float, default=D["mps_n_rev"],
                    help="MPS window in units of the expected t_rev (default: just past the first revival)")
    ap.add_argument("--mps_t_plot", type=float, default=D["mps_t_plot"],
                    help="MPS: extend the window to this time (cost ~ linear in it; check trunc_err)")
    ap.add_argument("--workers", type=int, default=None, help="ED workers (default: min(jobs, logical cores / 2))")
    ap.add_argument("--threads", type=int, default=None, help="BLAS threads per ED worker (default 1)")
    ap.add_argument("--mps_workers", type=int, default=None, help="MPS workers (default: one per MPS job)")
    ap.add_argument("--mps_threads", type=int, default=None,
                    help="BLAS threads per MPS worker (default: (logical cores / 2) / MPS jobs)")
    ap.add_argument("--outdir", default=D["outdir"])
    args = ap.parse_args()
    args.w_pairs = [tuple(float(x) for x in w.split(",")) for w in args.w_pairs] if args.w_pairs else D["w_pairs"]
    scan(args)