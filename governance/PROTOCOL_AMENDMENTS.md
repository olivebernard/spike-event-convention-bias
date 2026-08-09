# Protocol amendments

This append-only record distinguishes the prospectively frozen benchmark from analyses or corrections introduced after independent review. Existing entries are never rewritten; later changes must be added as new amendments that identify the entry they supersede.

## PA-001 — Guarded grid support, timing-cutoff sensitivity, replay scope, and Morris–Lecar provenance

- **Frozen:** 2026-08-09, before execution of the guarded-window analysis.
- **Trigger:** Independent audit of release candidate `e1e82a8c70ab` identified phase-dependent observation support, cutoff-sensitive timing categories, an overbroad phase-zero replay claim, and an unsupported exact-source/excitability label for the Morris–Lecar tuple.
- **Status:** Post-audit robustness, sensitivity, and provenance work. This amendment does not alter the immutable raw trajectories or retrospectively redefine any new analysis as confirmatory.

### Prospectively frozen work retained unchanged

The original factorial benchmark, event conventions, pair matcher, merge rule, canonical scope, and primary normalized-q95 category cutoff of 0.005 reference median ISI remain as originally frozen. The original grid-phase analysis detected events over each phase's native valid recorded window. Its results remain a diagnostic sensitivity rather than the primary phase presentation.

### Outcomes visible when this amendment was written

The authors and analyst had already seen the following audit results:

- the native phase-window analysis classified 84 of 2,352 canonical pair-strata as changing across phases;
- an audit crop-to-common-support-before-detection reconstruction classified 53 of 2,352 rows as changing;
- the original 0.005 timing cutoff classified 124 dense and 1,585 sampled pair records as timing-discordant, while audit reconstructions at cutoffs 0.01, 0.02, 0.05, and 0.10 produced dense counts 101, 68, 32, and 9 and sampled counts 1,366, 1,000, 456, and 120;
- the primary boundary policy yielded a six-of-six canonical cell existence result, while edge censoring reduced it to four of six;
- the existing phase-zero replay gate did not compare every generated metric; and
- the exact Morris–Lecar tuple was implemented, but its `type_ii` label and attribution to St-Hilaire and Longtin were not adequately supported.

These values are diagnostic reference points, not targets for the amended analyses.

### PA-001A — Guarded common evaluation after detection

For each canonical trajectory, sampling mode, and output interval, the amended primary grid-phase robustness analysis shall:

1. generate all eight phase-specific sampled traces from the same dense reference trajectory;
2. apply anti-alias filtering to the complete dense trajectory before downsampling and retain the existing quantitative filter-settling exclusion;
3. record each phase's valid sampling-support interval and define
   \[
   I^\cap_\theta =
   [\max_\phi t_{\mathrm{start},\phi},\,\min_\phi t_{\mathrm{stop},\phi}];
   \]
4. define the detector-context guard
   \[
   g_\theta = \max(2\Delta,\,w_{\mathrm{merge}},\,\max_i \operatorname{ISI}^{\mathrm{ref}}_i);
   \]
5. use the fixed half-open interval
   \[
   I^{\mathrm{eval}}_\theta =
   [I^\cap_{\mathrm{start}}+g_\theta,\,I^\cap_{\mathrm{stop}}-g_\theta);
   \]
6. detect and merge events on every complete valid phase-specific sampled trace;
7. only after detection and merging, retain localized events in the fixed evaluation interval; and
8. compare convention pairs using the same evaluation duration, matcher, and category rules at every phase.

An empty or scientifically inadequate guarded interval is rejected and reported; the guard is never silently reduced. The frozen primary labels are:

- `support_policy = guarded_common_evaluation_after_detection`
- `edge_policy = retain_full_detection_context_then_half_open_evaluation`
- `evaluation_inclusion = left_closed_right_open`

Every phase record must include:

```text
sampling_support_start
sampling_support_stop
filter_guard_width
detection_support_start
detection_support_stop
evaluation_start
evaluation_stop
detector_context_guard
merge_window
support_policy
edge_policy
evaluation_inclusion
grid_phase_fraction
grid_origin_offset
```

The maximum reference ISI is calculated from the dense reference event train required by the derivative-peak convention under the frozen detector configuration. `detection_support_start` and `detection_support_stop` denote the complete valid sampled trace supplied to detection, before event-time filtering. No numerical result is specified by this policy.

Two secondary policies are retained:

- `native_phase_dependent_recorded_window`, reproducing the original analysis; and
- `intersect_and_crop_before_detection`, reproducing the audit diagnostic.

Acceptance requires two independent implementations to agree exactly on retained event sets, pair rows, and summaries under the guarded policy. Native and crop-first outputs must reproduce the earlier results or any difference must be reconciled explicitly.

### PA-001B — Timing-cutoff sensitivity

The immutable pairwise ledger shall be reclassified at normalized-q95 cutoffs 0.005, 0.01, 0.02, 0.05, and 0.10 reference median ISI. Category precedence remains: event-set discordant, non-evaluable, timing-discordant, within tolerance. Row-level and scope-by-cutoff outputs must be checksummed. The 0.005 cutoff remains the original operational rule and is not interpreted as a natural boundary. Audit counts listed above are reconciliation checks, not optimization targets.

### PA-001C — Phase-zero replay scope

The native phase-zero replay gate shall compare only the quantities it explicitly reconstructs:

- sampled-trajectory checksum;
- event count for each convention;
- matched-pair count;
- pair classification;
- q95 absolute shift; and
- unmatched fraction.

Reports and manuscript text must enumerate these fields and must not claim reproduction of “all metrics.”

### PA-001D — Morris–Lecar provenance correction

The implemented parameter values remain frozen. St-Hilaire and Longtin shall not be cited as the exact tuple source, and `type_ii` or `class II` shall not appear in configuration, tables, prose, or figure labels. The model shall be described as using a “frozen Morris–Lecar parameter tuple.” Each value must be documented with the best traceable source, distinguishing a source that uses a tuple from evidence that it originated the tuple. No new bifurcation or excitability-class analysis is introduced.

### Claim and artifact impact

This amendment affects the grid-phase ledger and summary, timing-cutoff ledger and summary, phase-zero replay report, Morris–Lecar metadata, manuscript Methods/Results/Discussion, Figure 2 and its source manifest, Online Resource tables, claim ledger, validation reports, and release manifests. It does not change the original dense or sampled factorial records. The manuscript must state:

> The original factorial benchmark and primary category rule were prospectively frozen; the grid-support and timing-cutoff analyses were added after independent audit and are reported as post hoc robustness analyses.

## PA-002 — Prospective clarification of PA-001A guard operands

- **Frozen:** 2026-08-09, before execution of the guarded-window analysis.
- **Trigger:** Implementation review found that PA-001A did not name the exact dense event train used for the maximum reference ISI or numerically define a “too short” evaluation interval.
- **Outcomes visible:** Only the diagnostic values listed in PA-001 were visible. No guarded-window event set, pair row, or summary had been computed.
- **Status:** Prospective clarification of the post-audit robustness policy; no result is targeted.

The derivative-peak convention partitions a trace by voltage-peak anchors. Accordingly, `max_reference_isi` is the maximum positive successive difference between event times returned by the frozen dense `vpeak_quadratic` convention, after its frozen merge rule. A cell is rejected if fewer than two such anchors exist or if this quantity is not finite and positive.

For every sampling mode and interval, the guarded evaluation interval is rejected as too short unless its duration is at least `max_reference_isi`. Sampling support means the first and last time coordinates remaining after the quantitative anti-alias settling exclusion (or the full point-sampled support). Detection support is that same complete valid phase-specific trace. These rules are applied identically by both implementations.
