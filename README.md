# Event conventions and finite sampling shape spike-time measurements

This repository contains the code, governed artifacts, and canonical Springer manuscript
for a finite fixed-trajectory benchmark of how eight operational event conventions,
sampling, filtering, support, and edge policies shape derived spike times and event sets.
A frozen burst endpoint is retained as an explicit positive-state coverage audit.

Version 1.1.0 is the reproducibility package for the finite benchmark described in the
manuscript. The study is an operating map over its frozen design, not a safety certification,
biological prevalence claim, or universal spike-time definition.

Repository: <https://github.com/olivebernard/spike-event-convention-bias>

## Authors

- G. Blake Pierpoint — Department of Biomedical Engineering, Whiting School of
  Engineering, Johns Hopkins University, 3400 North Charles Street, Baltimore, Maryland
  21218, USA; Weyl Center for Mathematical Physics, 1235 Pennsylvania
  Avenue SE, Suite 1294, Washington, DC 20003, USA —
  [ORCID 0000-0001-8288-8549](https://orcid.org/0000-0001-8288-8549)
- Olivier Bernard — UFR PhITEM (Physics, Engineering, Earth, Environment, Mechanics),
  Université Grenoble Alpes, 230 rue de la Physique, 38400 Saint-Martin-d'Hères, France;
  Weyl Center for Mathematical Physics, 1235 Pennsylvania Avenue SE, Suite 1294,
  Washington, DC 20003, USA —
  [ORCID 0009-0007-0177-1607](https://orcid.org/0009-0007-0177-1607)
- Yichen Liu — Department of Computer Science and Engineering, Shanghai Jiao Tong
  University, 800 Dongchuan Road, Shanghai 200240, China; Weyl Center for Mathematical
  Physics, 1235 Pennsylvania Avenue SE, Suite 1294, Washington, DC 20003, USA —
  [ORCID 0009-0005-2367-1493](https://orcid.org/0009-0005-2367-1493)

Correspondence: [gpierpo1@jh.edu](mailto:gpierpo1@jh.edu)

## Citation

Citation metadata are provided in [CITATION.cff](CITATION.cff). The versioned archive is
[10.5281/zenodo.21855370](https://doi.org/10.5281/zenodo.21855370).

## Full reproduction

Requirements: Git, CPython 3.12, `uv` 0.12 or later, and Tectonic 0.17. Run from a clean
Windows worktree:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/reproduce_release.ps1
```

With `just` installed, the equivalent command is:

```powershell
just reproduce
```

The command installs the frozen environment, lints and tests the repository, runs analytic
controls, executes the 12-cell confirmatory matrix and a governed rerun, derives all
tables, regenerates the post-hoc exploratory edge plus post-confirmatory
numerical-boundary and eight-phase sampling-grid audits, rebuilds the burst
coverage and reference-characterization audits, reruns the timing-cutoff and all three
grid-support policies, cross-checks the guarded policy with the independent implementation,
verifies the checked-in figure sources, and semantically validates the canonical Springer
article and Online Resource across repeat builds. Raw attempts are immutable and ignored by
Git; every run and derived artifact is checksum-indexed.

For a fast installation and control check:

```powershell
uv sync --frozen --extra dev
uv run pytest -q
uv run spikebias smoke
```

To verify the checked-in robustness analyses and Biological Cybernetics figures:

```powershell
uv run python validation/timing_cutoff_sensitivity.py --check
uv run python validation/grid_support_sensitivity.py --check
uv run python validation/guarded_phase_independent.py --check
uv run python validation/compare_guarded_phase_implementations.py --check
uv run python scripts/build_biological_cybernetics_figures.py --check
powershell -NoProfile -ExecutionPolicy Bypass -File manuscript/springer/build.ps1 -VerifySemantics
```

The versioned release contains the authenticated confirmatory raw bundle used by these
checks. A fresh full reproduction writes a new immutable run rather than overwriting it.

The canonical journal manuscript is the Springer Nature `[iicol]` source under
`manuscript/springer/`. Build its article, scientific Online Resource, semantic QA report,
and deterministic submission source ZIP with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File manuscript/springer/build.ps1 -VerifySemantics
```

Every distributed file is size- and SHA-256-indexed in
`PUBLIC_SNAPSHOT_MANIFEST.json`. The GitHub version tag and Zenodo record identify the same
versioned release payload.

## Primary evidence boundary

- All 12 confirmatory cells completed, and a same-code, same-configuration,
  same-recorded-environment-signature governed rerun reproduced 12/12 cell artifacts
  bitwise. This is repeatability evidence, not independent replication.
- Under the primary 0.25-ISI matcher, 0/168 dense canonical comparisons were
  event-set-discordant; 9/168 were event-set-discordant under the prespecified tighter
  matcher.
- Under the primary recorded-window rule, 308/2,352 sampled canonical comparisons were
  event-set-discordant; a post-hoc exploratory edge censor retained 243/2,352 and
  event-set-discordant outcomes in 4/6 canonical cells.
- In the post-audit guarded common-evaluation phase analysis, 38/2,352 baseline canonical
  pair-strata changed category across eight phases; two independent implementations agreed
  exactly on 5,376 event-set records, 18,816 pair records, and the summary projection.
  Native-window and crop-before-detection sensitivities reproduced the earlier 84/2,352
  and 53/2,352 diagnostics. These policies define different support/edge estimands.
- At normalized-q95 cutoffs 0.005, 0.01, 0.02, 0.05, and 0.10, timing-discordant counts
  were 124, 101, 68, 32, and 9 for dense canonical rows and 1,585, 1,366, 1,000, 456,
  and 120 for sampled canonical rows. The original 0.005 cutoff is an operational rule,
  not a natural boundary.
- A protocol-motivated, post-confirmatory numerical audit applied operand-aware outward
  intervals after unblinding. It retained the frozen executed-scalar ledger
  (W/T/E/NE: 571/2,836/581/212) separately, while the interval policy classified
  575/2,832/581/212: exactly four analytic point rows moved from timing-discordant to
  within tolerance, and all 2,520 canonical rows were unchanged. Under the tighter matcher, the
  executed 571/2,571/846/212 became 575/2,566/847/212; the interval-primary-to-tighter
  comparison contained 266 timing-discordant-to-event-set-discordant changes, including one added
  close-doublet matcher-boundary row.
- The frozen burst rule made 0 positive calls in 1,200 event sets, so its 0/3,595
  matched-label-difference result cannot support burst robustness; 605 comparisons were
  structurally unavailable and 188 evaluable rows contained unmatched events outside that
  fraction.

The post-audit analysis history is recorded in
[`governance/PROTOCOL_AMENDMENTS.md`](governance/PROTOCOL_AMENDMENTS.md); each reported
result bundle carries its own checksummed manifest.

## Boundaries

- No experimental recordings, stochastic channels, or population sampling are used.
- Canonical references passed the prespecified middle-root event-time refinement probe and
  were independently equation-checked within the recorded validation scope; this is not a
  full-state or every-feature convergence claim.
- Constructed phase-shift and synchrony reversals are existence controls only.
- The reporting profile requires linked trajectory, sampling, configuration, and
  implementation provenance for exact replay.

## Licences

Software, configuration, and scripts are BSD-3-Clause. Generated machine-readable data
and non-manuscript reproducibility documentation are CC BY 4.0 within the exact scope in
[`LICENSES/DATA_AND_DOCUMENTATION_CC_BY_4.0.md`](LICENSES/DATA_AND_DOCUMENTATION_CC_BY_4.0.md).
Manuscript text, article PDFs, publication figures, and third-party template files are
excluded from that CC BY grant; see [`LICENSES/README.md`](LICENSES/README.md).
