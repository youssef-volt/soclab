"""Every number in the README, recomputed. Writes the tables, results/bench.json and docs/index.html.

Nothing is cached: run this and `git status` has to be empty, which is the only check that the tables
in the README are the ones the code produces now.
"""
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
</main></body></html>
"""
    (DOCS / "index.html").write_text(html)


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
    data = {"error": errs, "nees": nees_rows, "r_scale": r_rows, "capacity": cap_rows}
    (RES / "bench.json").write_text(json.dumps(data, indent=1))
    replace_block("error", error_markdown(errs))
    replace_block("nees", nees_markdown(nees_rows))
    replace_block("r_scale", r_scale_markdown(r_rows))
    replace_block("capacity", capacity_markdown(cap_rows))
    page(data)
    print(error_markdown(errs)); print()
    print(nees_markdown(nees_rows)); print()
    print(r_scale_markdown(r_rows)); print()
    print(capacity_markdown(cap_rows))
    return data


if __name__ == "__main__":
    main()
