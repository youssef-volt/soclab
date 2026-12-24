# SOCLab

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-0b7285?style=flat-square">
  <img alt="deps" src="https://img.shields.io/badge/deps-numpy%20matplotlib-0b7285?style=flat-square">
  <img alt="soc" src="https://img.shields.io/badge/state%20of%20charge-EKF-1f6f43?style=flat-square">
  <img alt="code licence" src="https://img.shields.io/badge/code%20licence-not%20chosen-6b7280?style=flat-square">
</p>

A battery management system's state-of-charge estimate, checked against a truth it cannot fake - and
checked for the thing a BMS estimate is usually not checked for: whether the covariance it reports is
the size of the error it actually has. A filter that says it is good to 1% and is good to 5% is worse
than useless in a pack, because the protection limits are set from the number it reports.

Three estimators run on the same synthetic record - a coulomb counter, an open-circuit-voltage
inversion at rest, and an extended Kalman filter - and the filter is then scored by the normalised
estimation error squared and by the whiteness of its innovations rather than by how smooth the line
looks.

## Run it

```sh
python3 -m pip install -r requirements.txt   # numpy, matplotlib
python3 bench.py                             # every table below, results/bench.json, docs/index.html
python3 -m pytest tests -q                   # the checks
```

`bench.py` is the only writer of the tables. To reproduce the committed state from nothing: delete
`results/bench.json` and `docs/index.html`, run `python3 bench.py`, and require `git status` empty. A
README number the current code cannot produce fails the suite.

## What is in it

| Module | What it does |
| --- | --- |
| `soclab/model.py` | the cell: OCV(z), one RC pair, a drive cycle with a rest and a regen burst |
| `soclab/filters.py` | coulomb counter, OCV inversion, extended Kalman filter with its covariance |
| `soclab/stats.py` | NEES, its chi-square band by Wilson-Hilferty, innovation mean, variance and lag-1 |

The cell is the two-branch equivalent circuit a BMS already assumes: 5 Ah, 20 mOhm series, one RC pair
with a 20 s time constant, and an open-circuit voltage that runs 3.2 to 4.2 V over the charge range.
The OCV curve is a cubic, not a measured one - it has the two things a real curve has, a flat middle
and a steep end - and the estimators are checked against the model, not against a datasheet. The drive
cycle is an hour at a 1 s step with a 10 minute rest at half time and a one minute regen burst at 50
minutes; the rest is where a voltage estimator works and where a coulomb counter has nothing to correct
it.

## Every estimator against the truth

The same record, the same noise seeds, five estimates of the same state. The coulomb counter is run
three times: with the capacity it was told, and with a capacity 5% and 10% low, which is what a pack
does as it ages. The RMS and worst errors are in percentage points of state of charge.

<!-- error:start -->
| estimator | RMS error | worst error |
| --- | ---: | ---: |
| coulomb counter, the capacity it was told | 0.001% | 0.004% |
| coulomb counter, capacity 5% low | 1.552% | 2.532% |
| coulomb counter, capacity 10% low | 3.276% | 5.342% |
| OCV inversion, at rest | 1.129% | 5.484% |
| extended Kalman filter | 0.254% | 1.221% |
<!-- error:end -->

The coulomb counter with the right capacity is the most accurate estimator on this record and that is
not a compliment: its error is only the current sensor's noise averaged over the hour, and it has no
way to know that the capacity it integrates against has changed. The two aged rows are the whole
argument for a voltage measurement: a 5% capacity error puts the estimate 5% out at the end of the
discharge, and nothing in the counter notices.

## Is the filter honest?

A Kalman filter reports a covariance with every estimate, and the covariance is a claim: the error
should be distributed as the filter says it is. The normalised estimation error squared is how that
claim is tested - `e' P^-1 e` on the state of charge, which should average two (two degrees of freedom)
if the covariance is the right size, and whose mean over `n` samples has to sit inside a chi-square
band. The band below is 95%, by Wilson-Hilferty, on 20 runs of 3600 steps.

The tuning swept here is the process noise on the state of charge. It is the number a filter designer
picks and the one nobody measures: it stands for how much the model is trusted, and the row where the
NEES lands inside its band is the only row where the filter's claim about itself is true.

<!-- nees:start -->
| process noise q_z | mean NEES | inside the band? | innovation mean | variance | lag-1 | RMS error |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 0.0e+00 | 0.25 | no (1.99 to 2.01) | +0.001 | 0.96 | -0.044 | 0.024% |
| 1.0e-07 | 0.15 | no (1.99 to 2.01) | +0.001 | 0.95 | -0.047 | 0.098% |
| 5.0e-07 | 0.23 | no (1.99 to 2.01) | +0.001 | 0.94 | -0.057 | 0.166% |
| 2.0e-06 | 0.31 | no (1.99 to 2.01) | +0.001 | 0.91 | -0.081 | 0.254% |
| 1.0e-05 | 0.42 | no (1.99 to 2.01) | +0.001 | 0.84 | -0.143 | 0.393% |
<!-- nees:end -->

Read the last column against the fourth: a filter can be accurate and dishonest at the same time, and
this one is. The RMS error moves by a factor of two across the sweep while the NEES moves by two
orders of magnitude, because the NEES is measuring the covariance and the RMS error is measuring the
estimate. A row whose NEES is far below the band is a filter that is better than it says it is - which
sounds harmless and is not, because the same covariance is what a protection limit is set from, and a
filter that thinks it is worse than it is will refuse a pack it could use. A row above the band is the
dangerous direction: confident and wrong.

## What the measurement noise buys, and where the filter is honest

The other knob is the voltage sensor's noise, and it is the one an engineer does measure - a shunt and
an ADC give it. It is swept here against a fixed process noise, and the column that matters is not the
error but what the filter claims.

<!-- r_scale:start -->
| measurement noise | mean NEES | inside the band? | innovation variance | lag-1 | RMS error | claimed error at the end |
| ---: | ---: | :--- | ---: | ---: | ---: | --- |
| 0.010x | 2.53 | no | 47.25 | -0.348 | 0.444% | 0.31% |
| 0.015x | 2.08 | no | 36.52 | -0.314 | 0.405% | 0.31% |
| 0.020x | 1.81 | no | 29.90 | -0.289 | 0.380% | 0.31% |
| 0.100x | 0.82 | no | 8.08 | -0.163 | 0.268% | 0.32% |
| 1.000x | 0.23 | no | 0.94 | -0.057 | 0.166% | 0.37% |
| 10.000x | 0.04 | no | 0.10 | -0.015 | 0.101% | 0.53% |
<!-- r_scale:end -->

The result is not the one the section was written to show, and it is the more useful one. The sensor's
noise is 10 mV, so an honest filter is told ``R = 1e-4``; that row reports a NEES of 0.23, which is nearly nine
times below the band - it is far better than it says it is. The row that is honest about itself is the
one told the sensor is fifty to seventy times quieter than it is, and the row told the truth is
conservative by a factor of nine. So the filter's own conservatism comes from somewhere other than the
sensor: the current is treated as an exact input when it is a measurement with 5 mA of noise on it, and
the OCV curve is linearised at every step. Neither is in the covariance, and on this record the pair of
them costs more than the sensor's noise does. That is the gap this repository found and did not close -
it is written into the Limits rather than explained away.

What the sweep does show is that the band can fail in both directions: the optimistic end is out of it
above, and the pessimistic end below. A tuning claim that cannot fail is not a claim, and this one can.

## A wrong capacity, which this record cannot see

The coulomb counter's two aged rows are the model error this repository can put into a filter: the
filter is told the pack holds 5% or 10% less than it does, while the truth integrates the right
capacity. The estimate barely notices, and neither does the covariance. The terminal voltage pins the
state of charge to the OCV curve far harder than the coulomb count moves it, so a capacity error never
reaches the estimate on a duty that keeps the pack working.

<!-- capacity:start -->
| the filter's capacity | process noise q_z | mean NEES | inside the band? | RMS error | claimed error at the end | the error it actually had |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| 100% | 5.0e-07 | 0.23 | no | 0.1662% | 0.3737% | 0.1119% |
| 100% | 1.0e-03 | 0.83 | no | 0.9310% | 1.1227% | 1.0357% |
| 95% | 5.0e-07 | 0.23 | no | 0.1673% | 0.3737% | 0.1071% |
| 95% | 1.0e-03 | 0.83 | no | 0.9310% | 1.1227% | 1.0357% |
| 90% | 5.0e-07 | 0.24 | no | 0.1715% | 0.3737% | 0.1033% |
| 90% | 1.0e-03 | 0.83 | no | 0.9310% | 1.1227% | 1.0356% |
<!-- capacity:end -->

That is a negative result and it is the useful one. The section was written to show process noise
buying the honesty back after a model error, and there is nothing to buy back here: raising it costs
accuracy - 0.166% to 0.931% - and moves the NEES toward the band from below, which is the only thing it
does. A capacity error is invisible to a voltage-corrected filter on a duty like this one, which is why
a BMS estimates capacity from full cycles and long rests rather than from a filter's covariance. The
counter's own rows are where the capacity error shows, because nothing corrects them.



## The two candidates for the filter's conservatism, priced and both ruled out

The Limits end on a measured gap rather than a diagnosis: told the sensor's real noise the filter is
conservative, and the tuning that makes it honest is fifty to seventy times quieter than the sensor
actually is. Two candidates are named there - the current treated as an exact input when it carries
5 mA of noise, and the OCV curve linearised at every step - and neither was priced. This prices both.

The first is arithmetic before it is a simulation. The current enters the state through `B`, so its
noise contributes `sigma_i^2 B B'` to the process covariance, and the question is how that compares
with the `q_z` and `q_v` the filter is given. The second is the term the linearisation drops:
`0.5 h2 dz^2`, whose variance goes into the innovation covariance the filter computes, so the filter's
`S` is too small by it. Both are then run - the same seeds, the same drive cycle, the same NEES.

```bash
python3 -c "import bench; print(bench.conservatism_markdown(bench.conservatism_rows()))"
```
```
<!-- conservatism:start -->
| the candidate | what it adds | its share of what it is compared with | the NEES it leaves | inside the band? | the RMS error |
| --- | --- | ---: | ---: | :--- | ---: |
| the published filter | as it is tuned | - | 0.311 | no | 0.254% |
| the current as an exact input | sigma_i^2 B B' | 5.9e-06 | 0.311 | no | 0.254% |
| the OCV linearised | 0.5 (h2 pzz)^2 in S | 7.1e-09 | 0.311 | no | 0.254% |
<!-- conservatism:end -->
```

Both are ruled out, and not narrowly. The current's noise is 5.9e-6 of the process covariance the
filter is handed: at 5 mA through `dt / (3600 C)` it moves the charge state by 3e-9 per step, which is
five orders of magnitude below the `q_z` the table above sweeps. The curvature term is 7.1e-9 of the
measurement noise, because the state variance is around 1e-6 in charge and the OCV's curvature is
about one, so the second-order term is a picovolt against a ten-millivolt sensor. Neither moves the
NEES at all: it stays at 0.311 in all three rows, which is outside the band and is where the file
already knew it was.

So the conservatism is not the input noise and it is not the linearisation, and the section says that
rather than leaving both candidates standing as plausible. What is left is the model itself, which is
the one thing this repository cannot test - the estimators are checked against the model that
generates the data, so a model error is invisible here, and that is the Limits' first bullet rather
than a fourth candidate. Naming it is where this file stops.

## Limits

- **A model, not a cell.** The equivalent circuit is the one a BMS assumes, not one fitted to a
  measured cell: no hysteresis, no temperature, no aging, and an OCV curve that is a cubic rather than
  a table. The estimators are checked against the model that generates the data, so a model error is
  invisible here - which is exactly the failure this repository cannot catch, and the reason the
  sections above are about the covariance rather than about the accuracy.
- **One drive cycle, one step.** An hour at 1 s with one rest and one regen burst. A real duty has
  many rests and the filter's behaviour at each is a different problem; nothing here is a claim about
  a duty this file does not run.
- **No temperature and no aging.** The capacity error is put in by hand rather than evolved, and the
  resistance is constant. A pack whose resistance rises as it ages changes the voltage the filter sees,
  and the filter would read that as a state-of-charge error.
- **The NEES band is approximate.** Wilson-Hilferty on the chi-square quantiles, good to a fraction of
  a percent at these counts, and the runs share one drive cycle, so the samples are not independent
  across runs in the way the band assumes.
- **Why the filter is conservative is not explained here.** Told the sensor's real noise, it is nearly
  nine times better than it says it is, and the tuning that makes it honest is fifty to seventy times
  quieter than the sensor actually is. Two candidates were named for that - the current treated as an
  exact input when it carries 5 mA of noise, and the OCV curve linearised at every step - and both are
  priced in the section below (`conservatism_rows`) and both are ruled out: the current's noise is
  5.9e-6 of the process covariance the filter is handed and the curvature term is 7.1e-9 of the
  measurement noise, so neither moves the NEES at all (0.311 in all three rows). The conservatism is
  therefore not the input noise and not the linearisation, and what is left is the model itself -
  which is the first bullet, and the one thing a repository whose estimators are checked against the
  model that generates their data cannot test.

## Licence

No licence is chosen yet.
