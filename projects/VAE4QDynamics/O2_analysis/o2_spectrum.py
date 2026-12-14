"""
Spectrum of the effective Floquet Hamiltonian O2 = [[S+,S-], S+ - S-]/6 (and of PXP for comparison) in the
two ring sectors that contain |Z2> [(k=0, I=+), (k=pi, I=-)], with the Z2 overlaps, symmetry checks and an
analysis of the scar tower.

Symmetry checks
  * O2 is real symmetric in each sector:   max|O2 - O2^T|
  * spectral reflection: Gamma = (-1)^N anticommutes with O2 (Gamma O2 Gamma = -O2, it is a product of an odd
    number of S+-), so E -> -E, and Gamma|Z2> = (-1)^{N/2}|Z2>, so |<Z2|E>|^2 = |<Z2|-E>|^2.
    Checked: max|E_sorted + E_sorted[::-1]| and max|p(E) - p(-E)| (projectors onto degenerate subspaces).
  * zero modes: the chiral index | #even - #odd | of each sector bounds their number from below.
Degenerate eigenspaces (zero modes, accidental degeneracies) make individual overlaps basis dependent, so
overlaps are always reported per eigenspace (|E - E'| < 1e-9 merged).

Tower analysis (both sectors together; tower states alternate between k=0 and k=pi)
  * spacing Omega_s: start from 2 pi / t_rev, with t_rev the first revival of F(t) computed from the spectrum,
    then pick in each window |E - k Omega_s| < Omega_s/2 the eigenspace with the largest overlap, refit
    E_k = k Omega_s (least squares through the origin, weighted by the overlaps), iterate to convergence.
    k = 0 is the zero-mode space.
  * isolation in overlap: p_k / median(bath overlaps in the window) and p_k / max(bath overlap in the window)
  * hybridisation: weight of the near-resonant cluster |E - E_k| < 0.05 Omega_s (finite-size mixing of the
    tower state with bath states); tower weight W = sum_k cluster weights (fraction of |Z2> in the tower)
  * isolation in energy: distance from E_k to the nearest bath level of the SAME sector (only these can
    mix), in units of the local mean level spacing of that sector
Fidelity check: F(t) of the full spectrum vs F(t) of the tower alone (first revival).
"""
import numpy as np
import scipy.linalg as la

from pxp_floquet import z2_sectors, first_revival
from vanvleck import O2


def spectrum(secs, op="O2"):
    """Per sector: eigenvalues, Z2 overlaps; plus checks. op = 'O2' or 'PXP'."""
    out, checks = [], {}
    for k, s in enumerate(secs):
        H = O2(s) if op == "O2" else s["PXP"]
        checks[f"asym_{k}"] = float(np.abs(H - H.T).max())
        G = np.diag((-1.0) ** s["n"])
        checks[f"anticomm_{k}"] = float(np.abs(G @ H @ G + H).max())
        E, V = la.eigh(H)
        out.append(dict(E=E, ov=np.abs(V.T @ s["z"]) ** 2, sector=np.full(len(E), k),
                        n_even=int(np.sum(s["n"] % 2 == 0)), n_odd=int(np.sum(s["n"] % 2 == 1))))
    return out, checks


def merge_degenerate(E, ov, sector, tol=1e-9):
    """Eigenspaces: one entry per degenerate group (within a sector), overlap = projector weight."""
    rows = []
    for k in np.unique(sector):
        m = sector == k
        e, p = E[m], ov[m]
        o = np.argsort(e)
        e, p = e[o], p[o]
        start = 0
        for i in range(1, len(e) + 1):
            if i == len(e) or e[i] - e[i - 1] > tol:
                rows.append((e[start:i].mean(), p[start:i].sum(), k, i - start))
                start = i
    rows.sort()
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2].astype(int), a[:, 3].astype(int)


def symmetry_report(spec, checks):
    E = np.concatenate([r["E"] for r in spec])
    ov = np.concatenate([r["ov"] for r in spec])
    sec = np.concatenate([r["sector"] for r in spec])
    Es, ps, ss, deg = merge_degenerate(E, ov, sec)
    rep = dict(checks)
    rep["E_reflection"] = float(np.max(np.abs(np.sort(E) + np.sort(E)[::-1])))
    # overlap reflection: p(E) vs p(-E) within each sector (Gamma preserves the sector)
    dev = 0.0
    for k in np.unique(ss):
        m = ss == k
        e, p = Es[m], ps[m]
        j = np.clip(np.searchsorted(e, -e), 0, len(e) - 1)
        j = np.where(np.abs(e[np.clip(j - 1, 0, None)] + e) < np.abs(e[j] + e), np.clip(j - 1, 0, None), j)
        dev = max(dev, float(np.max(np.abs(p - p[j]))))
    rep["ov_reflection"] = dev
    zero = np.abs(E) < 1e-8
    rep["n_zero"] = int(zero.sum())
    rep["index_bound"] = int(sum(abs(r["n_even"] - r["n_odd"]) for r in spec))
    rep["zero_weight"] = float(ov[zero].sum())
    return rep, (Es, ps, ss, deg)


def tower(Es, ps, ss, Omega0, kmax, n_iter=20):
    """Identify the scar tower E_k ~ k Omega_s; returns (Omega_s, rows)."""
    Om = Omega0
    for _ in range(n_iter):
        idx = {}
        for k in range(-kmax, kmax + 1):
            w = np.abs(Es - k * Om) < Om / 2
            if k == 0:
                w = np.abs(Es) < 1e-8 if np.any(np.abs(Es) < 1e-8) else w
            if w.any():
                idx[k] = np.nonzero(w)[0][np.argmax(ps[w])]
        ks = np.array([k for k in idx if k != 0])
        wk = ps[[idx[k] for k in ks]]                    # weighted by overlap: the tail (p ~ 1e-8) has no say
        Om_new = float(np.sum(wk * ks * Es[[idx[k] for k in ks]]) / np.sum(wk * ks**2))
        if abs(Om_new - Om) < 1e-12:
            break
        Om = Om_new
    rows = []
    others = np.ones(len(Es), bool)
    others[list(idx.values())] = False
    lev_by_sec = {k: np.sort(Es[ss == k]) for k in np.unique(ss)}
    for k in sorted(idx):
        i = idx[k]
        w = (np.abs(Es - k * Om) < Om / 2) & others
        bath = ps[w]
        clus = np.abs(Es - Es[i]) < 0.05 * Om
        lev = lev_by_sec[ss[i]]
        near = np.abs(lev - Es[i])
        near = np.sort(near[near > 1e-9])
        loc = lev[np.abs(lev - Es[i]) < Om / 2]
        mean_sp = (loc.max() - loc.min()) / max(len(loc) - 1, 1) if len(loc) > 1 else np.nan
        iso = ps[i] / np.median(bath) if len(bath) else np.nan
        rows.append(dict(k=k, E=Es[i], p=ps[i], sector=ss[i], isolated=bool(iso >= 100 and ps[i] >= 1e-6),
                         bath_median=float(np.median(bath)) if len(bath) else np.nan,
                         bath_max=float(bath.max()) if len(bath) else np.nan,
                         cluster=float(ps[clus].sum()),
                         gap_E=float(near[0]) if len(near) else np.nan, mean_spacing=float(mean_sp)))
    return Om, rows


def analyse(N, op, kmax=None, verbose=True):
    """Full analysis of `op` ('O2' or 'PXP') on a ring of N sites; returns a dict."""
    secs = z2_sectors(N)
    spec, checks = spectrum(secs, op)
    rep, (Es, ps, ss, deg) = symmetry_report(spec, checks)
    t_rev, F_rev = first_revival([dict(eps=r["E"], ov=r["ov"]) for r in spec])
    Om, rows = tower(Es, ps, ss, 2 * np.pi / t_rev, kmax or N // 2)
    rows = [r for r in rows if r["isolated"] or r["k"] == 0]
    W = sum(r["cluster"] for r in rows)
    # fidelity from the tower alone (tower eigenspaces + their clusters)
    keep = np.zeros(len(Es), bool)
    for r in rows:
        keep |= np.abs(Es - r["E"]) < 0.05 * Om
    t = np.linspace(0, 1.5 * t_rev, 3001)
    F_full = np.abs(np.exp(-1j * np.outer(t, Es)) @ ps) ** 2
    F_tow = np.abs(np.exp(-1j * np.outer(t, Es[keep])) @ ps[keep]) ** 2
    i = np.argmin(np.abs(t - t_rev))
    res = dict(N=N, op=op, dims=[len(r["E"]) for r in spec], rep=rep, t_rev=t_rev, F_rev=F_rev, Omega=Om,
               rows=rows, W=W, F_tower_at_trev=float(F_tow[i]), spectrum=(Es, ps, ss, deg), t=t,
               F_full=F_full, F_tower=F_tow)
    if verbose:
        print(f"\n=== {op}, N={N}: sector dims {res['dims']} ===")
        print(f"symmetric (max|H-H^T|): {max(rep['asym_0'], rep['asym_1']):.1e};  "
              f"Gamma H Gamma = -H: {max(rep['anticomm_0'], rep['anticomm_1']):.1e};  "
              f"spectrum E->-E: {rep['E_reflection']:.1e};  overlaps p(E)=p(-E): {rep['ov_reflection']:.1e}")
        print(f"zero modes: {rep['n_zero']} (chiral index bound {rep['index_bound']}), Z2 weight on them "
              f"{rep['zero_weight']:.4f}")
        print(f"t_rev = {t_rev:.3f}, F_rev = {F_rev:.4f}, f_rev = {-np.log(F_rev)/N:.5f};  tower spacing "
              f"Omega_s = {Om:.4f} (2 pi/t_rev = {2*np.pi/t_rev:.4f});  tower weight W = {W:.4f};  "
              f"F_tower(t_rev) = {res['F_tower_at_trev']:.4f}")
        print(f"{'k':>3s} {'E_k':>8s} {'dE_k/Om-1':>9s} {'sec':>3s} {'p_k':>9s} {'cluster':>9s} "
              f"{'p/median':>9s} {'p/max_bath':>10s} {'gap_E/mean':>10s}")
        for a, b in zip(rows, rows[1:] + [None]):
            dE = (b["E"] - a["E"]) / Om - 1 if b is not None else np.nan
            print(f"{a['k']:3d} {a['E']:+8.4f} {dE:+9.4f} {a['sector']:3d} {a['p']:9.2e} {a['cluster']:9.2e} "
                  f"{a['p']/a['bath_median']:9.1e} {a['p']/a['bath_max']:10.2f} {a['gap_E']/a['mean_spacing']:10.2f}")
    return res

