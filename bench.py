"""Every number in the README, recomputed. Writes the tables, results/bench.json and docs/index.html.

Nothing is cached: run this and `git status` has to be empty, which is the only check that the tables
in the README are the ones the code produces now.
"""
import math
import json
import pathlib

import numpy as np

from soclab import filters as F
from soclab import model as M
from soclab import stats as S

ROOT = pathlib.Path(__file__).resolve().parent
README = ROOT / "README.md"
DOCS = ROOT / "docs"
RES = ROOT / "results"

N_STEPS = 3600
N_RUNS = 20


def one_run(seed, r_ohm=None, **kw):
    truth = M.simulate(M.drive_cycle(N_STEPS))
    sensors = F.sensor_stream(truth, seed=seed)
    if r_ohm is None:
        r_ohm = sensors["sigma_v"] ** 2
    out = F.ekf(sensors["vterm"], sensors["current"], r_ohm=r_ohm, **kw)
    return truth, sensors, out


def error_rows(n_runs=N_RUNS):
    """Every estimator against the truth, on the same record: what each one's error is made of."""
    rows = []
    acc = {k: [] for k in ("cc0", "cc5", "cc10", "ocv_rest", "ekf")}
    for seed in range(n_runs):
        truth = M.simulate(M.drive_cycle(N_STEPS))
        sensors = F.sensor_stream(truth, seed=seed)
        z = truth["z"]
        acc["cc0"].append(F.coulomb_counter(sensors["current"]) - z)
        acc["cc5"].append(F.coulomb_counter(sensors["current"], capacity_ah=0.95 * M.CAPACITY_AH) - z)
        acc["cc10"].append(F.coulomb_counter(sensors["current"], capacity_ah=0.90 * M.CAPACITY_AH) - z)
        rest = slice(1800, 2400)
        inv = np.array([F.ocv_inversion(sensors["vterm"][k], 0.0) for k in range(*rest.indices(N_STEPS))])
        acc["ocv_rest"].append(inv - z[rest])
        out = F.ekf(sensors["vterm"], sensors["current"], r_ohm=sensors["sigma_v"] ** 2)
        acc["ekf"].append(out["z"] - z)
    labels = {"cc0": "coulomb counter, the capacity it was told",
              "cc5": "coulomb counter, capacity 5% low",
              "cc10": "coulomb counter, capacity 10% low",
              "ocv_rest": "OCV inversion, at rest",
              "ekf": "extended Kalman filter"}
    for key in ("cc0", "cc5", "cc10", "ocv_rest", "ekf"):
        e = np.concatenate(acc[key])
        rows.append({"key": key, "estimator": labels[key],
                     "rms_pct": 100.0 * float(np.sqrt(np.mean(e ** 2))),
                     "max_pct": 100.0 * float(np.max(np.abs(e)))})
    return rows


def error_markdown(rows) -> str:
    out = ["| estimator | RMS error | worst error |", "| --- | ---: | ---: |"]
    for r in rows:
        out.append("| %s | %.3f%% | %.3f%% |" % (r["estimator"], r["rms_pct"], r["max_pct"]))
    return "\n".join(out)


def mc(q_z=2e-6, r_scale=1.0, n_runs=N_RUNS, **kw):
    """The mean NEES and the whiteness over a set of runs, which is what a covariance claim needs."""
    scores = []
    norm = []
    errs = []
    _last_pzz = []
    for seed in range(n_runs):
        truth, sensors, out = one_run(seed, q_z=q_z, r_ohm=r_scale * sensors_sigma() ** 2, **kw)
        scores.append(S.nees(out["z"] - truth["z"], out["pzz"]))
        norm.append(out["innovation"] / np.sqrt(out["innovation_var"]))
        errs.append(out["z"] - truth["z"])
        _last_pzz.append(out["pzz"][-1])
    nees_all = np.concatenate(scores)
    white = S.whiteness(np.concatenate(norm))
    final_err = 100.0 * float(np.mean([abs(e[-1]) for e in errs]))
    return {"final_err_pct": final_err,
            "q_z": q_z, "r_scale": r_scale, "n_runs": n_runs, "n_samples": len(nees_all),
            "nees": float(np.mean(nees_all)), "band": S.nees_band(len(nees_all)),
            "whiteness": white, "rms_pct": 100.0 * float(np.sqrt(np.mean(np.concatenate(errs) ** 2))),
            "claimed_pct": 100.0 * float(np.sqrt(np.mean(_last_pzz)))}


def sensors_sigma():
    return 0.010


def nees_markdown(rows) -> str:
    out = ["| process noise q_z | mean NEES | inside the band? | innovation mean | variance | lag-1 | RMS error |",
           "| ---: | ---: | :--- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lo, hi = r["band"]
        out.append("| %.1e | %.2f | %s (%.2f to %.2f) | %+.3f | %.2f | %+.3f | %.3f%% |" % (
            r["q_z"], r["nees"], "yes" if lo <= r["nees"] <= hi else "no", lo, hi,
            r["whiteness"]["mean"], r["whiteness"]["variance"], r["whiteness"]["lag1"],
            r["rms_pct"]))
    return "\n".join(out)


def r_scale_markdown(rows) -> str:
    out = ["| measurement noise | mean NEES | inside the band? | innovation variance | lag-1 | RMS error | claimed error at the end |",
           "| ---: | ---: | :--- | ---: | ---: | ---: | --- |"]
    for r in rows:
        lo, hi = r["band"]
        out.append("| %.3fx | %.2f | %s | %.2f | %+.3f | %.3f%% | %.2f%% |" % (
            r["r_scale"], r["nees"], "yes" if lo <= r["nees"] <= hi else "no",
            r["whiteness"]["variance"], r["whiteness"]["lag1"], r["rms_pct"], r["claimed_pct"]))
    return "\n".join(out)


def capacity_markdown(rows) -> str:
    out = ["| the filter's capacity | process noise q_z | mean NEES | inside the band? | RMS error | claimed error at the end | the error it actually had |",
           "| ---: | ---: | ---: | :--- | ---: | ---: | ---: |"]
    for r in rows:
        lo, hi = r["band"]
        out.append("| %.0f%% | %.1e | %.2f | %s | %.4f%% | %.4f%% | %.4f%% |" % (
            100.0 * r["capacity_scale"], r["q_z"], r["nees"],
            "yes" if lo <= r["nees"] <= hi else "no", r["rms_pct"], r["claimed_pct"],
            r["final_err_pct"]))
    return "\n".join(out)


def page(data):
    """A self-contained page: the tables, no scripts, no network."""
    def table(md):
        rows = [ln for ln in md.splitlines() if ln.startswith("|")]
        cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in rows]
        head, body = cells[0], [c for c in cells[2:]]
        out = ["<table><thead><tr>" + "".join("<th>%s</th>" % h for h in head) + "</tr></thead><tbody>"]
        for r in body:
            out.append("<tr>" + "".join("<td>%s</td>" % c for c in r) + "</tr>")
        out.append("</tbody></table>")
        return "\n".join(out)
    html = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SOCLab - state of charge, and whether the filter is honest</title>
<style>
body{margin:0;background:#f7f6f3;color:#1c1c1c;font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:860px;margin:0 auto;padding:48px 22px 80px}
h1{font-size:30px;margin:0 0 6px}h2{font-size:19px;margin:36px 0 10px}
p.lede{color:#555;margin:0 0 8px}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px;background:#fff}
th,td{padding:7px 10px;border-bottom:1px solid #e6e3dc;text-align:right}
th:first-child,td:first-child{text-align:left}
</style></head><body><main>
<h1>SOCLab</h1>
<p class="lede">State of charge from an equivalent circuit: a coulomb counter, an OCV inversion and an
extended Kalman filter on one record, scored by the normalised estimation error squared and by the
whiteness of the innovations rather than by how smooth the line looks.</p>
<h2>Every estimator against the truth</h2>
""" + table(error_markdown(data["error"])) + """
<h2>Is the filter honest?</h2>
""" + table(nees_markdown(data["nees"])) + """
<h2>The measurement noise, and where the filter is honest</h2>
""" + table(r_scale_markdown(data["r_scale"])) + """
<h2>The capacity the filter was told</h2>
""" + table(capacity_markdown(data["capacity"])) + """
<h2>The two candidates for the filter's conservatism, priced and both ruled out</h2>
""" + table(conservatism_markdown(data["conservatism"])) + """
<h2>What model error it would take</h2>
""" + table(truth_error_markdown(data["truth_error"])) + """
<h2>A resistance that ages under the filter</h2>
""" + table(aging_markdown(data["aging"])) + """
<h2>A duty with many rests</h2>
""" + table(rest_markdown(data.get("rest") or rest_rows())) + """
</main></body></html>
"""
    (DOCS / "index.html").write_text(html)


#: the rest durations to price, s. The pack's own RC time constant is 20 s, so these bracket it: a
#: quarter of it, half, one, two, three, six and thirty.
REST_DURATIONS_S = (5.0, 10.0, 20.0, 40.0, 60.0, 120.0, 600.0)
REST_DRIVE_S = 600.0
REST_COUNT = 6


def rest_duty(rest_s, n_rests=REST_COUNT, drive_s=REST_DRIVE_S):
    """A duty with many rests instead of the one the file's own cycle has.

    The Limits say the file runs one drive cycle with one rest and one regen burst, and that a real
    duty has many rests. This is that duty: the same ten-minute drive repeated, with a rest of
    ``rest_s`` between each pair, so the only thing that changes across the table is how long the
    pack is left alone.
    """
    period = drive_s + rest_s
    t = np.arange(int(round(period * n_rests)))
    phase = np.mod(t, period)
    drive = 3.0 + 2.0 * np.sin(2.0 * np.pi * phase / 600.0) + 1.2 * np.sin(2.0 * np.pi * phase / 97.0)
    return np.where(phase < drive_s, drive, 0.0)


def rest_rows(durations=REST_DURATIONS_S, seeds=(0, 1, 2)):
    """What each rest length is worth to the two estimators that read a rest.

    The open-circuit inversion assumes the RC pair has decayed, and it is only right after a rest long
    against ``tau``. The filter does not assume that, so the rest should not matter to it - and the
    question the Limits leave open is whether a duty with many short rests changes either.

    Every row is the mean over three noise seeds of the error at the end of each rest, in state of
    charge, plus the filter's own reported sigma there. The longest rest is the control: at thirty
    time constants the inversion has nothing left to decay and its error has to be the noise.
    """
    rows = []
    for rest in durations:
        inv_err, ekf_err, sigmas, cc_err = [], [], [], []
        for seed in seeds:
            current = rest_duty(rest)
            truth = M.simulate(current)
            obs = F.sensor_stream(truth, seed=seed)
            est = F.ekf(obs["vterm"], obs["current"])
            cc = F.coulomb_counter(obs["current"])
            ends = [int(round(k * (REST_DRIVE_S + rest) + REST_DRIVE_S + rest)) - 1
                    for k in range(REST_COUNT)]
            for i in ends:
                inv_err.append(float(F.ocv_inversion(obs["vterm"][i], obs["current"][i]))
                               - float(truth["z"][i]))
                ekf_err.append(float(est["z"][i] - truth["z"][i]))
                sigmas.append(float(np.sqrt(est["pzz"][i])))
                cc_err.append(float(cc[i] - truth["z"][i]))
        rows.append({"rest_s": rest, "in_tau": rest / M.TAU_S,
                     "inversion_mean": float(np.mean(inv_err)),
                     "inversion_worst": float(np.max(np.abs(inv_err))),
                     "ekf_mean": float(np.mean(ekf_err)),
                     "ekf_worst": float(np.max(np.abs(ekf_err))),
                     "sigma": float(np.mean(sigmas)),
                     "coulomb_mean": float(np.mean(cc_err)),
                     "n": len(inv_err)})
    return rows


def rest_markdown(rows) -> str:
    out = ["| rest | in time constants | the inversion's error | its worst rest | the filter's error "
           "| the filter's own sigma |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.0f s | %.2f | %+.3f | %.3f | %+.3f | %.4f |" % (
            r["rest_s"], r["in_tau"], r["inversion_mean"], r["inversion_worst"],
            r["ekf_mean"], r["sigma"]))
    return "\n".join(out)


def replace_block(name, text):
    body = README.read_text()
    start = "<!-- %s:start -->" % name
    end = "<!-- %s:end -->" % name
    if start not in body or end not in body:
        raise SystemExit("README has no %s block" % name)
    head, rest = body.split(start, 1)
    _, tail = rest.split(end, 1)
    README.write_text(head + start + "\n" + text.strip() + "\n" + end + tail)


def main():
    RES.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    errs = error_rows()
    qs = [0.0, 1e-7, 5e-7, 2e-6, 1e-5]
    nees_rows = [mc(q_z=q) for q in qs]
    r_rows = [mc(q_z=qs[2], r_scale=s) for s in (0.01, 0.015, 0.02, 0.1, 1.0, 10.0)]
    cap_rows = []
    for scale in (1.0, 0.95, 0.90):
        for q in (qs[2], 1e-3):
            r = mc(q_z=q, capacity_ah=scale * M.CAPACITY_AH)
            r["capacity_scale"] = scale
            cap_rows.append(r)
    cons = conservatism_rows()
    data = {"error": errs, "nees": nees_rows, "r_scale": r_rows, "capacity": cap_rows,
            "conservatism": cons}
    (RES / "bench.json").write_text(json.dumps(data, indent=1))
    replace_block("error", error_markdown(errs))
    replace_block("nees", nees_markdown(nees_rows))
    replace_block("r_scale", r_scale_markdown(r_rows))
    replace_block("capacity", capacity_markdown(cap_rows))
    replace_block("conservatism", conservatism_markdown(cons))
    truth_err = truth_error_rows()
    data["truth_error"] = truth_err
    replace_block("truth_error", truth_error_markdown(truth_err))
    aging = aging_rows()
    data["aging"] = aging
    replace_block("aging", aging_markdown(aging))
    rest = rest_rows()
    data["rest"] = rest
    replace_block("rest", rest_markdown(rest))
    page(data)
    print(error_markdown(errs)); print()
    print(nees_markdown(nees_rows)); print()
    print(r_scale_markdown(r_rows)); print()
    print(capacity_markdown(cap_rows)); print()
    print(conservatism_markdown(cons)); print()
    print(truth_error_markdown(truth_err))
    return data


#: the model errors a real cell would carry and this one does not: the truth is generated with them
#: and the filter is run with its own nominal parameters, so what moves is the model and not the tuning
TRUTH_R0_SCALES = (0.5, 0.8, 0.9, 0.95, 1.0, 1.02, 1.05, 1.08, 1.09, 1.095, 1.10, 1.2, 1.5)
TRUTH_CAPACITY_SCALES = (0.90, 0.95, 1.0, 1.05, 1.10)
TRUTH_OCV_OFFSETS_V = (-0.020, -0.010, 0.0, 0.010, 0.020)


def truth_error_run(seed, r0_scale=1.0, capacity_scale=1.0, ocv_offset_v=0.0):
    """One run against a truth that is not the model the filter was given.

    The filter is the published one, with its own parameters; only the record it is handed was made by
    a different cell. That is the failure the Limits say this repository cannot catch, so it is priced
    rather than disclaimed.
    """
    current = M.drive_cycle(N_STEPS)
    truth = M.simulate(current, r0=M.R0_OHM * r0_scale,
                       capacity_ah=M.CAPACITY_AH * capacity_scale)
    if ocv_offset_v:
        truth["vterm"] = truth["vterm"] + ocv_offset_v
    sensors = F.sensor_stream(truth, seed=seed)
    out = F.ekf(sensors["vterm"], sensors["current"], r_ohm=sensors["sigma_v"] ** 2)
    return truth, sensors, out


def truth_error_nees(r0_scale=1.0, capacity_scale=1.0, ocv_offset_v=0.0, n_runs=10):
    """The NEES and the error when the truth carries that model error."""
    scores, errs = [], []
    for seed in range(n_runs):
        truth, _sensors, out = truth_error_run(seed, r0_scale, capacity_scale, ocv_offset_v)
        scores.append(S.nees(out["z"] - truth["z"], out["pzz"]))
        errs.append(out["z"] - truth["z"])
    all_scores = np.concatenate(scores)
    return {"nees": float(np.mean(all_scores)), "band": S.nees_band(len(all_scores)),
            "rms_pct": 100.0 * float(np.sqrt(np.mean(np.concatenate(errs) ** 2))),
            "n_samples": len(all_scores)}


#: how much the truth's series resistance rises over the hour, as a fraction of its start
AGING_GROWTH = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
#: segments the hour is cut into for the rising resistance - the truth is exact inside each, and the
#: step at a boundary is one 1 s sample of the record the filter never sees
AGING_SEGMENTS = 12


def aging_run(seed, growth):
    """One run against a truth whose resistance rises over the hour, which the filter's model does not.

    The Limits say a pack whose resistance rises as it ages changes the voltage the filter sees, and
    the filter would read that as a state-of-charge error. This is that record: the truth is
    integrated in twelve segments with ``r0`` climbing linearly from its nominal value to
    ``r0 (1 + growth)``, carried forward in state, and the published filter is handed the result with
    its own constant ``r0``.
    """
    current = M.drive_cycle(N_STEPS)
    n = len(current)
    step = n // AGING_SEGMENTS
    z = np.empty(n)
    v = np.empty(n)
    vterm = np.empty(n)
    z0, v0 = 0.90, 0.0
    for k in range(AGING_SEGMENTS):
        lo = k * step
        hi = n if k == AGING_SEGMENTS - 1 else (k + 1) * step
        share = k / float(AGING_SEGMENTS - 1)
        r0 = M.R0_OHM * (1.0 + growth * share)
        seg = M.simulate(current[lo:hi], z0=z0, v0=v0, r0=r0)
        z[lo:hi] = seg["z"]
        v[lo:hi] = seg["v"]
        vterm[lo:hi] = seg["vterm"]
        z0, v0 = float(seg["z"][-1]), float(seg["v"][-1])
    truth = {"z": z, "v": v, "vterm": vterm, "current": current}
    sensors = F.sensor_stream(truth, seed=seed)
    out = F.ekf(sensors["vterm"], sensors["current"], r_ohm=sensors["sigma_v"] ** 2)
    return truth, sensors, out


def aging_nees(growth, n_runs=10):
    scores, errs, finals = [], [], []
    for seed in range(n_runs):
        truth, _sensors, out = aging_run(seed, growth)
        scores.append(S.nees(out["z"] - truth["z"], out["pzz"]))
        errs.append(out["z"] - truth["z"])
        finals.append(abs(float(out["z"][-1] - truth["z"][-1])))
    all_scores = np.concatenate(scores)
    return {"nees": float(np.mean(all_scores)), "band": S.nees_band(len(all_scores)),
            "rms_pct": 100.0 * float(np.sqrt(np.mean(np.concatenate(errs) ** 2))),
            "final_pct": 100.0 * float(np.mean(finals))}


def aging_rows(growths=AGING_GROWTH):
    rows = []
    for growth in growths:
        r = aging_nees(growth)
        lo, hi = r["band"]
        rows.append({"growth": growth, "nees": r["nees"], "band": r["band"],
                     "inside": bool(lo <= r["nees"] <= hi), "rms_pct": r["rms_pct"],
                     "final_pct": r["final_pct"]})
    return rows


def aging_markdown(rows) -> str:
    import textwrap
    out = ["| the resistance rises over the hour by | NEES | the band | inside it | RMS error | error at the end |",
           "| ---: | ---: | --- | :---: | ---: | ---: |"]
    for r in rows:
        out.append("| %+.0f%% | %.3f | %.2f to %.2f | %s | %.3f%% | %.3f%% |" % (
            100.0 * r["growth"], r["nees"], r["band"][0], r["band"][1],
            "yes" if r["inside"] else "no", r["rms_pct"], r["final_pct"]))
    return "\n".join(out)


def truth_error_rows():
    """What model error it would take to move the filter's own NEES into its own band."""
    rows = []
    for scale in TRUTH_R0_SCALES:
        r = truth_error_nees(r0_scale=scale)
        rows.append({"kind": "series resistance", "setting": scale, "label": "%+.1f%%" % (100 * (scale - 1)),
                     "nees": r["nees"], "band": r["band"], "rms_pct": r["rms_pct"]})
    for scale in TRUTH_CAPACITY_SCALES:
        r = truth_error_nees(capacity_scale=scale)
        rows.append({"kind": "capacity", "setting": scale, "label": "%+.1f%%" % (100 * (scale - 1)),
                     "nees": r["nees"], "band": r["band"], "rms_pct": r["rms_pct"]})
    for offset in TRUTH_OCV_OFFSETS_V:
        r = truth_error_nees(ocv_offset_v=offset)
        rows.append({"kind": "OCV offset", "setting": offset, "label": "%+.0f mV" % (1000 * offset),
                     "nees": r["nees"], "band": r["band"], "rms_pct": r["rms_pct"]})
    for row in rows:
        lo, hi = row["band"]
        row["inside"] = bool(lo <= row["nees"] <= hi)
    return rows


def truth_error_markdown(rows) -> str:
    import textwrap
    out = ["| the truth's model error | NEES | the band | inside it | RMS error |",
           "| --- | ---: | --- | :---: | ---: |"]
    for r in rows:
        out.append("| %s %s | %.3f | %.2f to %.2f | %s | %.3f%% |" % (
            r["kind"], r["label"], r["nees"], r["band"][0], r["band"][1],
            "yes" if r["inside"] else "no", r["rms_pct"]))
    out.append("")
    by = {(r["kind"], r["label"]): r for r in rows}
    nominal = by[("series resistance", "+0.0%")]
    below = by[("series resistance", "+9.5%")]
    above = by[("series resistance", "+10.0%")]
    caps = [r for r in rows if r["kind"] == "capacity"]
    cap_lo = min(caps, key=lambda r: r["nees"])
    cap_hi = max(caps, key=lambda r: r["nees"])
    out.append(textwrap.fill(
        "The nominal row is the control: with no model error at all the filter reads %.3f against a "
        "band of %.2f to %.2f, which is the gap the section above reported. The sweep brackets the "
        "error that would close it: nine and a half per cent in the series resistance reads %.3f, below "
        "the band, and ten per cent reads %.3f, above it - so a model error between those two puts the "
        "NEES inside. That is the uncomfortable answer, and it is about the test rather than the "
        "filter: the NEES cannot tell conservative tuning from a nine per cent resistance error. What "
        "can tell them apart is the error the model error costs - %.3f%% at the ten per cent row "
        "against the nominal %.3f%% - and the published filter's error is the small one. A capacity "
        "error, on the other hand, this test cannot see at all: ten per cent either way moves the NEES "
        "by %.3f, from %.3f to %.3f, because this cycle's net charge is small enough that the capacity "
        "barely changes the trajectory."
        % (nominal["nees"], nominal["band"][0], nominal["band"][1], below["nees"], above["nees"],
           above["rms_pct"], nominal["rms_pct"], cap_hi["nees"] - cap_lo["nees"],
           cap_lo["nees"], cap_hi["nees"]), width=92))
    return chr(10).join(out)


#: the current sensor's own noise, A - the shunt and the ADC, and the number the filter ignores
SIGMA_I_A = 0.005


def conservatism_rows(sigma_i_a: float = SIGMA_I_A, q_z: float = 2e-6, q_v: float = 1e-6):
    """The two candidates the Limits name for the filter's conservatism, priced one at a time.

    The Limits end on a measured gap rather than a diagnosis: told the sensor's real noise the filter
    is nearly nine times better than it says, and the tuning that makes it honest is fifty to seventy
    times quieter than the sensor. Two candidates are named - the current treated as an exact input,
    and the OCV curve linearised at every step - and neither was priced. This prices both.

    The first is arithmetic before it is a simulation. The current enters the state through ``B``, so
    its noise contributes ``sigma_i^2 B B'`` to the process covariance, and the question is how that
    compares with the ``q_z`` and ``q_v`` the filter is given. The second is the term the
    linearisation drops: ``0.5 h2 dz^2``, whose variance goes into the innovation covariance the
    filter computes, so the filter's ``S`` is too small by it and its gain too large - which makes it
    less conservative, not more, if the term is significant.

    Both are then run: the NEES of the filter as published, with the current's noise in Q, and with the
    curvature in S, over the same seeds and the same drive cycle.
    """
    dt, cap = M.DT_S, M.CAPACITY_AH
    decay = math.exp(-dt / M.TAU_S)
    b_z = -dt / (3600.0 * cap)
    b_v = M.R1_OHM * (1.0 - decay)
    q_from_i_z = (sigma_i_a * b_z) ** 2
    q_from_i_v = (sigma_i_a * b_v) ** 2
    rows = [{"candidate": "the published filter", "detail": "as it is tuned",
             "share_of_q": None, "nees": mc(q_z=q_z)["nees"], "band": mc(q_z=q_z)["band"],
             "rms_pct": mc(q_z=q_z)["rms_pct"]},
            {"candidate": "the current as an exact input", "detail": "sigma_i^2 B B'",
             "share_of_q": max(q_from_i_z / q_z, q_from_i_v / q_v),
             "nees": mc(q_z=q_z, sigma_i_a=sigma_i_a)["nees"],
             "band": mc(q_z=q_z)["band"], "rms_pct": mc(q_z=q_z, sigma_i_a=sigma_i_a)["rms_pct"]},
            {"candidate": "the OCV linearised", "detail": "0.5 (h2 pzz)^2 in S",
             "share_of_q": 0.5 * ((2.0 * M.OCV_COEFFS[2] + 6.0 * M.OCV_COEFFS[3] * 0.90) * 1e-6) ** 2
             / 1e-4,
             "nees": mc(q_z=q_z, curvature=True)["nees"], "band": mc(q_z=q_z)["band"],
             "rms_pct": mc(q_z=q_z, curvature=True)["rms_pct"]}]
    for r in rows:
        lo, hi = r["band"]
        r["inside"] = bool(lo <= r["nees"] <= hi)
    return rows


def conservatism_table(rows) -> str:
    """The table on its own, for the page."""
    return "\n".join([ln for ln in conservatism_markdown(rows).splitlines() if ln.startswith("|")])


def conservatism_markdown(rows) -> str:
    out = ["| the candidate | what it adds | its share of what it is compared with "
           "| the NEES it leaves | inside the band? | the RMS error |",
           "| --- | --- | ---: | ---: | :--- | ---: |"]
    for r in rows:
        out.append("| %s | %s | %s | %.3f | %s | %.3f%% |" % (
            r["candidate"], r["detail"],
            "%.1e" % r["share_of_q"] if r["share_of_q"] is not None else "-",
            r["nees"], "yes" if r["inside"] else "no", r["rms_pct"]))
    return "\n".join(out)


if __name__ == "__main__":
    main()
