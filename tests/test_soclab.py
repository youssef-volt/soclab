"""The checks: the model against its own closed forms, and the filter's claims against its errors."""
import pathlib

import numpy as np
import pytest

from soclab import filters as F
from soclab import model as M
from soclab import stats as S


def test_the_ocv_curve_is_monotone_and_spans_the_pack():
    z = np.linspace(0.0, 1.0, 201)
    v = M.ocv(z)
    assert np.all(np.diff(v) > 0.0)
    assert v[0] == pytest.approx(3.2) and v[-1] == pytest.approx(4.2)
    # the slope the filter linearises through is the derivative of the curve, not a table
    assert M.docv_dz(0.5) == pytest.approx((M.ocv(0.5 + 1e-6) - M.ocv(0.5 - 1e-6)) / 2e-6, rel=1e-6)


def test_the_coulomb_counter_is_exact_on_a_known_capacity():
    """The control: with the capacity it was told, the counter has no error at all."""
    current = np.full(3600, 2.0)
    z = F.coulomb_counter(current, z0=1.0)
    # 2 A for an hour is 2 Ah out of 5, so the state falls by 0.4
    assert z[-1] == pytest.approx(1.0 - (3599 * 2.0) / 3600.0 / 5.0, rel=1e-12)
    assert z[0] == pytest.approx(1.0)


def test_a_capacity_error_is_the_counter_error():
    """A counter told the wrong capacity drifts by exactly the ratio, which is what a pack does."""
    current = np.full(3600, 2.0)
    right = F.coulomb_counter(current, z0=1.0)
    low = F.coulomb_counter(current, z0=1.0, capacity_ah=0.95 * M.CAPACITY_AH)
    assert np.max(np.abs(low - right)) == pytest.approx(0.05 * (1.0 - right[-1]) / 0.95, rel=0.02)


def test_the_ocv_inversion_recovers_a_rested_pack():
    for z0 in (0.2, 0.5, 0.9):
        v = M.ocv(z0)
        assert F.ocv_inversion(v, 0.0) == pytest.approx(z0, abs=1e-6)


def test_the_ekf_beats_the_open_loop_counter_when_the_capacity_is_wrong():
    truth = M.simulate(M.drive_cycle(3600))
    sensors = F.sensor_stream(truth, seed=7)
    ekf = F.ekf(sensors["vterm"], sensors["current"], r_ohm=sensors["sigma_v"] ** 2)
    counter = F.coulomb_counter(sensors["current"], capacity_ah=0.90 * M.CAPACITY_AH)
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    assert rms(ekf["z"] - truth["z"]) < rms(counter - truth["z"])
    assert rms(ekf["z"] - truth["z"]) < 0.01


def test_the_band_is_a_band_and_it_can_fail_both_ways():
    """The NEES of an overconfident filter has to leave the band upward, a lazy one downward."""
    lo, hi = S.nees_band(3600)
    assert 1.9 < lo < 2.0 and 2.0 < hi < 2.1
    # a filter told the sensor is far quieter than it is believes itself too much
    truth = M.simulate(M.drive_cycle(3600))
    sensors = F.sensor_stream(truth, seed=11)
    tight = F.ekf(sensors["vterm"], sensors["current"], r_ohm=0.01 * sensors["sigma_v"] ** 2, q_z=5e-7)
    loose = F.ekf(sensors["vterm"], sensors["current"], r_ohm=10.0 * sensors["sigma_v"] ** 2, q_z=5e-7)
    n_tight = float(np.mean(S.nees(tight["z"] - truth["z"], tight["pzz"])))
    n_loose = float(np.mean(S.nees(loose["z"] - truth["z"], loose["pzz"])))
    assert n_tight > hi, n_tight
    assert n_loose < lo, n_loose


def test_the_innovations_are_whiter_when_the_filter_believes_its_sensor():
    truth = M.simulate(M.drive_cycle(3600))
    sensors = F.sensor_stream(truth, seed=3)
    honest = F.ekf(sensors["vterm"], sensors["current"], r_ohm=sensors["sigma_v"] ** 2, q_z=5e-7)
    tight = F.ekf(sensors["vterm"], sensors["current"], r_ohm=0.01 * sensors["sigma_v"] ** 2, q_z=5e-7)
    w_honest = S.whiteness(honest["innovation"] / np.sqrt(honest["innovation_var"]))
    w_tight = S.whiteness(tight["innovation"] / np.sqrt(tight["innovation_var"]))
    assert abs(w_honest["lag1"]) < abs(w_tight["lag1"]), (w_honest, w_tight)
    assert abs(w_honest["variance"] - 1.0) < 0.2


def test_the_chi_square_band_matches_the_definition():
    # for a large sample the band has to close on the two degrees of freedom it is claiming
    lo, hi = S.nees_band(100000)
    assert lo == pytest.approx(2.0, abs=0.02) and hi == pytest.approx(2.0, abs=0.02)


def test_the_readme_claims_match_the_band_it_prints():
    """A published claim has to be checkable: the table says every row is outside the band, and the
    two ends have to leave it in opposite directions or the band is not doing any work."""
    import re
    readme = (pathlib.Path(__file__).resolve().parent.parent / "README.md").read_text()
    block = readme.split("<!-- r_scale:start -->")[1].split("<!-- r_scale:end -->")[0]
    rows = [ln for ln in block.splitlines() if ln.startswith("| ") and "x |" in ln]
    assert len(rows) >= 4, rows
    nees = [float(ln.split("|")[2]) for ln in rows]
    verdicts = [ln.split("|")[3].strip() for ln in rows]
    assert all(v == "no" for v in verdicts), verdicts
    assert max(nees) > 2.02 and min(nees) < 1.98, nees
    # and the band the table prints is the one the code computes at that sample count
    lo, hi = S.nees_band(20 * 3600)
    printed = re.findall(r"\((\d+\.\d+) to (\d+\.\d+)\)", readme)
    assert printed, "the NEES table should print its band"
    assert float(printed[0][0]) == pytest.approx(lo, abs=0.01)
    assert float(printed[0][1]) == pytest.approx(hi, abs=0.01)
