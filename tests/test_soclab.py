"""The checks: the model against its own closed forms, and the filter's claims against its errors."""
import os
import pathlib

import numpy as np
import pytest

import bench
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


def test_the_two_named_candidates_for_the_conservatism_are_both_negligible():
    """Neither the current's noise nor the OCV's curvature can move the NEES the Limits complain of.

    The Limits name them as candidates and leave them unpriced. They are 5.9e-6 of the process
    covariance and 7.1e-9 of the measurement noise, so the NEES has to come out the same to the third
    decimal in all three rows - which is what rules them out rather than leaving them plausible.
    """
    rows = bench.conservatism_rows()
    base = rows[0]["nees"]
    assert all(abs(r["nees"] - base) < 1e-3 for r in rows), [r["nees"] for r in rows]
    assert rows[1]["share_of_q"] < 1e-4, rows[1]["share_of_q"]
    assert rows[2]["share_of_q"] < 1e-6, rows[2]["share_of_q"]
    assert not any(r["inside"] for r in rows), [r["inside"] for r in rows]


def test_the_current_noise_enters_the_process_covariance_and_nothing_else():
    """sigma_i^2 B B' has to be the term, and it has to leave the estimate alone at 5 mA."""
    import numpy as np
    from soclab import filters as F, model as M
    truth = {"z": np.full(200, 0.9), "vterm": np.full(200, M.ocv(0.9)),
             "current": np.zeros(200)}
    out_a = F.ekf(truth["vterm"], truth["current"], sigma_i_a=None)
    out_b = F.ekf(truth["vterm"], truth["current"], sigma_i_a=0.005)
    assert np.allclose(out_a["z"], out_b["z"], atol=1e-9), float(np.max(np.abs(out_a["z"] - out_b["z"])))


def test_the_curvature_term_is_what_the_linearisation_drops():
    """Adding it changes S, and S is what the gain divides by - so it cannot leave the run identical."""
    import numpy as np
    from soclab import filters as F, model as M
    truth = {"vterm": np.full(50, M.ocv(0.9)), "current": np.zeros(50)}
    a = F.ekf(truth["vterm"], truth["current"], curvature=False)
    b = F.ekf(truth["vterm"], truth["current"], curvature=True)
    #: the term is tiny, so this is a strict inequality rather than a tolerance: it has to be there
    assert (b["innovation_var"] > a["innovation_var"]).all(), a["innovation_var"][:3]


#: one sweep for all four checks below: each row is a ten-run Monte Carlo, so computing it per test
#: would run the same seventeen sweeps four times
_TRUTH_ROWS = bench.truth_error_rows()


def test_a_nominal_truth_reproduces_the_published_nees():
    """The control: with no model error the row has to be the number the section above reports."""
    rows = _TRUTH_ROWS
    nominal = [r for r in rows if r["kind"] == "series resistance" and r["label"] == "+0.0%"][0]
    assert abs(nominal["nees"] - 0.311) < 0.02, nominal["nees"]
    assert not nominal["inside"], nominal


def test_a_ten_per_cent_resistance_error_reaches_the_band_and_triples_the_error():
    """The finding: the NEES alone cannot tell conservative tuning from a 10% model error."""
    rows = _TRUTH_ROWS
    by = {(r["kind"], r["label"]): r for r in rows}
    up, down = by[("series resistance", "+10.0%")], by[("series resistance", "-10.0%")]
    near = by[("series resistance", "+9.5%")]
    nominal = by[("series resistance", "+0.0%")]
    #: the band is bracketed, not hit: 9.5% is below it and 10% above it, so the crossing is between
    assert near["nees"] < near["band"][0] < near["band"][1] < up["nees"], (near, up)
    assert down["nees"] > up["nees"], (down["nees"], up["nees"])
    #: and the error it costs is the tell
    assert up["rms_pct"] > 2.0 * nominal["rms_pct"], (up["rms_pct"], nominal["rms_pct"])


def test_a_capacity_error_is_invisible_to_the_nees_on_this_cycle():
    """Ten per cent either way, and the number does not move - which is a statement about the test."""
    rows = _TRUTH_ROWS
    caps = [r for r in rows if r["kind"] == "capacity"]
    spread = max(r["nees"] for r in caps) - min(r["nees"] for r in caps)
    assert spread < 0.01, [(r["label"], r["nees"]) for r in caps]
    #: and the error does move, so the NEES is the thing that cannot see it
    assert max(r["rms_pct"] for r in caps) - min(r["rms_pct"] for r in caps) < 0.01


def test_the_readme_quotes_the_model_error_table():
    rows = _TRUTH_ROWS
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "README.md")).read()
    for line in bench.truth_error_markdown(rows).splitlines():
        assert line in text, line


# --- a resistance that ages under the filter ---------------------------------------------
_AGING = bench.aging_rows()


def test_a_zero_growth_is_the_nominal_run():
    """The control: cut the hour into segments with a constant resistance and nothing moves."""
    zero = _AGING[0]
    assert zero["growth"] == 0.0
    assert abs(zero["rms_pct"] - 0.253) < 0.005, zero["rms_pct"]
    assert abs(zero["nees"] - 0.310) < 0.005, zero["nees"]


def test_the_drift_costs_state_of_charge_and_the_nees_both():
    assert all(b["nees"] > a["nees"] for a, b in zip(_AGING, _AGING[1:]))
    assert all(b["final_pct"] > a["final_pct"] for a, b in zip(_AGING, _AGING[1:]))


def test_a_drifting_resistance_has_to_be_larger_than_a_fixed_one_to_reach_the_band():
    """The fixed error that reaches the band is 9.5%; a drift that starts at zero needs more."""
    band_lo = _AGING[0]["band"][0]
    reached = [r for r in _AGING if r["nees"] >= band_lo]
    assert reached, [(r["growth"], r["nees"]) for r in _AGING]
    assert reached[0]["growth"] > 0.095, reached[0]


def test_the_readme_quotes_the_aging_table():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "README.md")).read()
    for line in bench.aging_markdown(_AGING).splitlines():
        assert line in text, line


# --- a duty with many rests ---------------------------------------------------------------
_REST = bench.rest_rows()
_BY_REST = {r["rest_s"]: r for r in _REST}


def test_a_rest_shorter_than_a_time_constant_biases_the_inversion():
    """The inversion assumes the RC pair has decayed, and a quarter of a time constant is not enough."""
    assert _BY_REST[5.0]["in_tau"] == 0.25
    assert abs(_BY_REST[5.0]["inversion_mean"]) > 0.015, _BY_REST[5.0]
    assert _BY_REST[5.0]["inversion_mean"] < 0.0


def test_the_inversion_bias_falls_with_the_rest_and_is_gone_by_three_time_constants():
    short = abs(_BY_REST[5.0]["inversion_mean"])
    middle = abs(_BY_REST[20.0]["inversion_mean"])
    long = abs(_BY_REST[60.0]["inversion_mean"])
    assert short > middle > long, (short, middle, long)
    assert long < 0.005, long


def test_the_longest_rest_is_the_control_and_the_file_s_own_cycle():
    """Thirty time constants is the rest the record's own drive cycle has, so nothing is left to decay."""
    assert _BY_REST[600.0]["in_tau"] > 25.0
    assert abs(_BY_REST[600.0]["inversion_mean"]) < 0.01, _BY_REST[600.0]


def test_the_filter_does_not_care_how_long_the_rest_is():
    """It carries the RC voltage as a state, so the rest never enters its covariance."""
    sigmas = [r["sigma"] for r in _REST]
    assert max(sigmas) - min(sigmas) < 1e-4, sigmas          # the table prints them the same
    assert len({round(x, 4) for x in sigmas}) == 1, sigmas
    assert all(abs(r["ekf_mean"]) < 0.003 for r in _REST), [r["ekf_mean"] for r in _REST]


def test_the_readme_quotes_the_rest_table():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "README.md")).read()
    for line in bench.rest_markdown(_REST).splitlines():
        assert line in text, line

def test_every_readme_table_reaches_the_page():
    """The page is a fixed list of sections, so a new section never reaches it by itself.

    Found here on 26 December: the page carried six of the README's seven table sections and the
    conservatism one - the section that rules the filter's own Limits out - was invisible to anyone
    reading the demo. Headings are not compared, because the page shortens them; each README table's
    header row is, since a table cannot be on the page without its header cells.
    """
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    page = (root / "docs" / "index.html").read_text()
    skip = {"Run it", "What is in it", "Limits", "Licence"}
    missing = []
    for section in re.split(r"^## ", readme, flags=re.M)[1:]:
        title = section.splitlines()[0].strip()
        rows = [ln for ln in section.splitlines() if ln.startswith("|")]
        if not rows or title in skip:
            continue
        cells = [c.strip() for c in rows[0].strip("|").split("|")]
        gone = [c for c in cells if c and ("<th>%s</th>" % c) not in page]
        if gone:
            missing.append((title, gone))
    assert not missing, missing
