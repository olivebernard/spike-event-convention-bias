# Frozen statistical analysis specification

**Status:** frozen pre-pilot reference specification with explicitly labelled
post-confirmatory documentation and numerical-boundary addenda. Git history
preserves the original text; the addenda do not rewrite the immutable raw
ledger.

## Design and estimands

The experiment is a finite, predeclared matrix of fixed trajectories, model
regimes, sampling modes/grids, convention pairs, and declared downstream
comparisons.  It is not a random sample from a population of neurons or model
systems.  Every design cell is reported, with model-stratified median, IQR,
range, exact counts, and failure/exclusion ledger entries.

The primary cell-level estimands are: paired signed and absolute event-time
shift (and shift divided by reference median ISI); unmatched event fraction;
downstream sensitivity divided by its fixed time/phase scale; and the
deterministic conclusion-reversal indicator.  The summary estimand supplied to
the reference bootstrap is explicitly named as `mean`, `median`, or
`proportion`; `proportion` is the mean of binary 0/1 trajectory/regime-unit
values.  No p-values are calculated or interpreted.

## Units, pairing, and pseudoreplication prevention

The unit supplied to uncertainty calculations is a **trajectory/regime unit**:
one fixed checksummed trajectory in one named regime after its paired
convention comparison has been reduced to the declared summary value.  Events,
PRC phases, output samples, and repeated convention-pair rows within that unit
are not independent resampling units.  Paired contrasts are computed within a
trajectory before aggregating.  Each unit has an immutable trajectory ID,
regime ID, model ID, and frozen stratum label; duplicate unit keys are rejected.

For every summary, retain unit count per stratum and report leave-one-model-out
descriptive estimates.  These checks expose dependence on a single model but
do not turn the finite design into a population sample.

## Bootstrap uncertainty

The descriptive bootstrap uses exactly **5,000** draws and NumPy's
`default_rng` with seed **13014**.  Units are sorted by stratum/model/regime/
trajectory ID before draws, then resampled with replacement independently
within each frozen stratum, preserving the observed number of units per
stratum.  A replicate pools the resampled trajectory/regime-unit values and
recomputes the explicit estimand.  The reported interval is the linear 2.5th
and 97.5th percentile of the 5,000 replicate estimates.  It quantifies
finite-design resampling stability only; it is not a confidence statement
about all neurons, models, or laboratories.

## Exact reversal accounting and Wilson interval

For each eligible conclusion comparison, retain a `ReversalCell` record.  Its
denominator includes every evaluable cell.  The only allowed exclusion is a
**structurally non-evaluable** cell (for example a frozen-rule indeterminate
PRC category or propagated tie); it must have `reversal = null` and a
non-empty machine-readable exclusion reason.  Evaluable cells must have a
boolean reversal, so an implementation/environment failure cannot silently
shrink the denominator.  Report total cells, numerator, denominator,
structural non-evaluable count, and counts by reason.  If no cell is evaluable,
the fraction and Wilson interval are undefined and reported as such.

For exact numerator \(x\) and denominator \(n>0\), the descriptive 95% Wilson
score interval uses \(z=1.959963984540054\), \(p=x/n\):

\[
 c = \frac{p + z^2/(2n)}{1+z^2/n}, \qquad
 h = \frac{z\sqrt{p(1-p)/n + z^2/(4n^2)}}{1+z^2/n},
\]

and reports \([\max(0,c-h), \min(1,c+h)]\).  This is descriptive precision
for the finite matrix, not a hypothesis test.

## Cell classification

For every primary convention pair, a cell is classified with the following
strict-priority rule:

1. **unsafe** if there is a count difference, any unmatched event, or a
   categorical conclusion reversal;
2. otherwise **non-evaluable** if no matched event remains (in the executed
   design this means both event sets are empty);
3. otherwise **timing-sensitive** if the 95th percentile absolute shift is
   strictly greater than 1% of reference median ISI or strictly greater than
   10% of the metric's fixed time/phase scale;
4. otherwise **safe**.

Equality with either timing threshold remains safe.  Unsafe wins even when the
shift is small; it is never downgraded by a timing threshold.  Reasons and the
two numerical thresholds are returned with each classification.

Stratum and cell envelopes use the complete priority
`unsafe > non_evaluable > timing_sensitive > safe`. This paragraph documents
the executed zero-match branch and aggregation order, which were incompletely
spelled out in the original prose but are present in the versioned analysis
implementation and frozen `analysis_tables.json` definitions.

## Post-confirmatory numerical-boundary addendum

The raw confirmatory implementation evaluated strict comparisons in scalar
binary64 arithmetic. After unblinding, an independent methods review found
rows mathematically on the equality side whose final scalars crossed a boundary
because of cancellation and normalization. The immutable scalar ledger remains
the record of execution. A separate checksum-bound derived-layer correction
uses outward-rounded binary64 intervals built from stored event-time and ISI
operands:

- a matcher substitution is allowed only when the entire event-distance
  interval is strictly below the entire matching-scale interval;
- timing-sensitive is assigned only when the entire linearly interpolated q95
  interval is strictly above at least one entire materiality-threshold
  interval; and
- interval overlap resolves to the prospectively specified equality side
  (matcher substitution forbidden; timing equality safe).

The correction policy, interval endpoints, affected-row keys, before/after
partitions, and canonical-invariance checks are stored under
`results/exploratory/numerical-boundary-confirmatory/`. Because the policy was
formalized after unblinding, the before/after views are reported together and
wider tolerance bands are not recast as confirmatory rules.

## Missingness, failures, multiplicity, and interpretation

All attempted cells—including `INPUT_*`, `ENVIRONMENT_FAILURE`,
`IMPLEMENTATION_FAILURE`, `REFERENCE_DISAGREEMENT`,
`NUMERICAL_NONCONVERGENCE`, and `CLASSIFICATION_AMBIGUITY`—remain in the
machine-readable manifest with their reason code.  A failure is not discarded
from a reversal denominator merely because it is inconvenient.  Only a
frozen-rule structural non-evaluability determination may exclude a comparison,
and its reason remains visible.  A reference disagreement or nonconvergence
vetoes the affected claim rather than being averaged away.

The convention/model/sampling matrix has many related contrasts.  We therefore
make no multiplicity-adjusted significance claims, no selective thresholding,
and no familywise or population-prevalence claims.  The result is a complete
finite-design map with exact counts, descriptive intervals, all cells, and
leave-one-model-out sensitivity summaries.  Positive controls, negative
controls, convergence checks, and independent validation determine whether an
analysis result may support a claim; this reference module alone does not.
