import os
import sys

import numpy as np
from scipy.special import jn_zeros

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "O2_analysis"))
from pxp_floquet import z2_sectors, floquet_spectrum, first_revival   # noqa: E402
from vanvleck import VanVleck, O2, O2_tunable_check, g2                # noqa: E402


def test_sectors_contain_z2():
    secs = z2_sectors(10)
    assert np.isclose(sum(np.sum(s["z"] ** 2) for s in secs), 1.0)
    for s in secs:
        np.testing.assert_allclose(s["PXP"], s["PXP"].T, atol=1e-12)


def test_o2_tunable_matches_commutator_form():
    assert O2_tunable_check(L=10) < 1e-12


def test_second_order_term_at_bessel_zero():
    s = z2_sectors(10)[0]
    om, a = 3.0, jn_zeros(1, 1)[0]
    vv = VanVleck(s, om, a * om, om, nmax=2)
    assert np.linalg.norm(vv.K(0)) < 1e-10 and np.linalg.norm(vv.K(1)) < 1e-10
    K2 = om ** 2 * vv.K(2)
    assert np.linalg.norm(K2 - g2(a, 1) * O2(s)) / np.linalg.norm(K2) < 1e-8


def test_pxp_revival_time():
    secs = z2_sectors(12)
    spec = [dict(eps=np.linalg.eigvalsh(s["PXP"]), ov=None) for s in secs]
    for r, s in zip(spec, secs):
        E, V = np.linalg.eigh(s["PXP"])
        r["ov"] = np.abs(V.T @ s["z"]) ** 2
    t_rev, F_rev = first_revival(spec)
    assert abs(t_rev - 4.79) < 0.05 and 0.7 < F_rev < 0.95


def test_floquet_quasienergies_in_zone():
    secs = z2_sectors(8)
    om = 6.0
    for r, s in zip(floquet_spectrum(secs, om, 1.3 * om, om), secs):
        assert np.all(np.abs(r["eps"]) <= om / 2 + 1e-9)
        assert np.isclose(r["ov"].sum(), np.sum(s["z"] ** 2))       # Floquet modes are orthonormal
