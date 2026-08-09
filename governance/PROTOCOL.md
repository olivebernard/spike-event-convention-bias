# Frozen scientific protocol

**Frozen:** 2026-07-29, before pilot results  
**Phase 0 tag:** `phase0-pass`  
**Status:** primary endpoints and interpretation rules frozen; pilot may calibrate only the items explicitly listed below.

## Estimand and design

The primary estimand is the paired change caused by applying two operational event conventions to the same checksummed high-resolution trajectory. Definition contrast, timestamp localization, merge/refractory handling, and sampled-data effects are reported separately before any combined analysis.

The design contains:

1. analytic transverse, asymmetric, grazing, close-doublet, and shape-only perturbation controls;
2. Hodgkin–Huxley, Morris–Lecar, Izhikevich, and Hindmarsh–Rose strata;
3. a synthetic paired-waveform/synthetic-train synchrony tier; and
4. point-sampled and anti-aliased sampled-data strata derived from the same reference trace.

No external trace or simulator-produced model file is required. Published equations and parameters are independently implemented and cited.

## Eight primary convention IDs

| ID | Predicate | Timestamp |
|---|---|---|
| `vth_low_root` | upward voltage crossing, low fixed level | high-resolution bracketed root |
| `vth_mid_root` | upward voltage crossing, middle fixed level | high-resolution bracketed root |
| `vth_high_root` | upward voltage crossing, high fixed level | high-resolution bracketed root |
| `vth_mid_grid` | first output sample at/above middle level after a below sample | sample time |
| `vth_mid_linear` | same middle crossing | linear interpolation between bracketing samples |
| `vpeak_quadratic` | local voltage maximum | three-point quadratic refinement when concave; otherwise sample maximum plus flag |
| `dvdt_peak_quadratic` | maximum positive derivative preceding each voltage event | quadratic refinement |
| `dvdt_threshold_linear` | upward crossing of a frozen derivative level | linear interpolation |

For physical-voltage models and analytic signals, initial voltage levels are -20, 0, and +20 mV. For Hindmarsh–Rose they are 0, 0.5, and 1 model voltage unit. The pilot may change a model’s levels only if a prespecified level is outside every included waveform; the replacement must be fixed before confirmatory configuration and logged as a deviation. The derivative level is calibrated in the pilot to 20% of the median reference-event peak derivative within each model stratum, then frozen as a numeric value.

The primary merge window is 1 ms for physical-time models/analytic signals and 2 model-time units for Hindmarsh–Rose. Zero-merge and doubled-window runs are declared sensitivities. Izhikevich reset time is a labelled reference annotation, never silently substituted for a primary convention.

## Trajectory and sampling protocol

Continuous models use SciPy DOP853 with dense output and initial `rtol=1e-10`, component-scaled `atol`, and a maximum step no larger than one twentieth of the shortest observed upstroke. Izhikevich is integrated piecewise to its published reset event. Reference trajectories are sampled uniformly at 0.002 ms (physical-time strata) or 0.005 model-time units (Hindmarsh–Rose), then checksummed.

Reference acceptance requires two refinements (tighter tolerance/half maximum step or half output spacing). The estimated remaining event-time error must be below `1e-4 * min(median_ISI, primary_metric_scale)` and show stable decrease. Otherwise the cell is `NUMERICAL_NONCONVERGENCE`.

Physical-time output intervals are 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, and 1.0 ms. Hindmarsh–Rose uses the same numeric factors in model-time units. Point sampling is the output-grid experiment. A separate zero-phase low-pass stratum uses a cutoff at 0.4 times the target Nyquist frequency before decimation; edge transients are excluded by a recorded guard interval.

## Event matching and endpoints

Order-preserving dynamic programming matches events with substitution cost `|dt| / (0.25 * reference median ISI)` and insertion/deletion cost 1. Matches at or above the gap cost remain unmatched. A 0.10-ISI cost scale is the frozen sensitivity. The full match ledger is retained.

Primary endpoints:

- signed/absolute pairwise convention-induced time shift and shift divided by median ISI;
- unmatched event fraction with split/merge reason;
- downstream sensitivity divided by the metric’s fixed time/phase scale;
- conclusion reversal under the rules below.

Secondary endpoints are ISI and rate change, burst-label change, van Rossum distance, phase-locking magnitude/mean lag, and phase-resolved PRC difference.

## Conclusion rules

PRC stimulus phase is defined by the dense middle-threshold reference and never rephased by convention. A PRC is Type I if no phase has a negative shift beyond the error budget and at least one has a positive shift beyond it; Type II if both signs occur beyond the budget; otherwise it is indeterminate. A reversal is a change between Type I and Type II, not movement into/out of indeterminate.

Synchrony ranking uses van Rossum distance with `tau = 0.05 * reference median ISI`; `tau = 0.02` and `0.10 * ISI` are frozen sensitivities. A reversal requires a strict change in ordering between two predeclared pair conditions beyond the propagated detector/reference tie budget. Phase lag is reported but is not used to manufacture a ranking.

A design cell is called **unsafe** if a legitimate convention causes an unmatched event or categorical reversal. It is called **timing-sensitive** (not unsafe) if the 95th percentile absolute shift exceeds 1% of ISI or 10% of the metric time scale. A **safe operating cell** has neither outcome and remains below both thresholds across primary convention pairs. These are engineering interpretation thresholds, not hypothesis-test alpha levels.

## Statistics and multiplicity

The matrix is a finite design, not a random sample from all neurons. Report every cell, model-stratified medians/IQR/ranges, exact numerators/denominators, and descriptive Wilson intervals for reversal fractions. Stratified bootstrap intervals over trajectory/regime units use 5,000 draws and seed 13014. No p-values, significance-driven selection, or familywise population claims are made.

## Pilot-permitted calibration

The pilot may adjust integration duration, transient discard, input current within a cited regime to satisfy inclusion, maximum step for convergence, per-model derivative threshold, and grid density near a detected failure boundary. It may not change the primary endpoints, eight convention families, event matcher, conclusion rules, materiality rules, model classes, or null-valid interpretation. Every adjustment is logged before `configs/confirmatory.yaml` is created.

## Gates and stop rules

- Analytic truth, schema, and metamorphic controls must pass.
- Independent detector A/B tolerances are `max(3 * analytic/reference error, 3 * refinement change, 3 * A/B discrepancy on controls)` and are frozen numerically after the pilot.
- Pilot positive controls must be positive, negative controls negative, and all four model classes evaluable.
- Confirmatory execution is immutable, complete, and blinded at the convention-label conclusion stage.
- At least 10% of cells (minimum 20 when available) are stratified-rerun; at least 95% must reproduce within tolerance.
- Total compute is capped at 200 CPU-hours and 25 GB. Two bounded retries are allowed for implementation/environment failures; all attempts remain in the ledger.

Any unresolved reference disagreement, missing manifest cell, result-conditioned rule change, or critical red-team finding vetoes the affected claim.
