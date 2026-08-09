# Deterministic run analysis

`validation/analysis_pipeline.py` accepts one completed immutable run manifest,
validates its frozen inputs, environment digest, ledger, artifact inventory,
canonical JSON serialization, file checksums, trajectory checksums, and all
cell identities before calculating a result.

Run from the repository root:

```powershell
uv run python scripts/analyze_run.py `
  --manifest results/raw/<run-id>/manifest.json `
  --derived-dir results/derived/<run-id> `
  --repository-root .
```

The derived directory must be empty. The command writes immutable canonical
CSV tables, the same records in `analysis_tables.json`, and
`analysis_manifest.json` with source/output checksums and row counts.

Analysis grains are explicit:

- `pairwise_comparisons` has all 28 legitimate pairs for the dense stratum and
  every sampled stratum.
- `blinded_pairwise_comparisons` has the identical rows and estimands but
  replaces convention names with `K01` through `K08`. The assignment
  is frozen independently of results by sorting SHA-256 ranks of
  `UTF8("13016|" + convention_id)`. The manifest records the mapping digest and a
  label-invariant digest over row multiplicity, classifications, denominators,
  and numerical estimands. The mapping itself is deliberately not written to
  the blinded CSV.
- `matching_sensitivity` independently reconstructs the frozen 0.10-ISI
  matcher ledger for every pair/stratum and reports its classification,
  unmatched fraction, timing summaries, and change from the primary
  0.25-ISI matcher.
- `stratum_classifications` has one row per trajectory/regime and operating
  stratum. It applies the frozen priority across exactly 28 pairs and retains
  class counts and endpoint maxima. The confirmatory matrix therefore has
  10 standard cells times 15 strata = 150 rows; this is the safe/unsafe
  operating map.
- `cell_classifications` has one trajectory/regime risk envelope. Its
  classification is the worst across all those pairs; unsafe has priority,
  and a non-evaluable pair prevents a safe or timing-sensitive claim.
- `dense_merge_sensitivity` reports zero, primary, and doubled merge-window
  event/suppression counts for each of eight conventions in every standard
  dense cell.
- `calibration_refinement` records the derivative threshold, the declared
  `5 * threshold` upstroke-peak proxy, detector tolerance, and both reference
  refinement changes and their acceptance limit for every standard cell.
- model summaries use one trajectory/regime value per model and report
  median, linear-interpolation IQR, and range.
- bootstrap intervals resample trajectory/regime units within model strata,
  with exactly 5,000 draws and seed 13014. Pair rows, events, and sampled
  strata are never resampling units.
- analytic PRC categories and synthetic synchrony rankings remain separate
  control tables and separate reversal denominators.

Exact numerators, denominators, structural exclusions, and descriptive Wilson
intervals are retained. No p-values or population-prevalence claims are
produced. Raw artifacts are read-only and no table is manually transcribed.

Analysis schema 2 captures provenance before creating any derived output:
analysis-code commit, initial Git cleanliness (including untracked files),
analysis environment and its digest, source-run commit/environment/config
digests, blinding seed and mapping digest, parent-manifest digest, and every
output checksum. All CSV/JSON writes remain exclusive-create and canonical;
rerunning requires a fresh empty destination.
