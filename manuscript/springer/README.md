# Biological Cybernetics source package

This directory is the journal-facing Springer Nature source for the full Research-category article
“Event conventions and finite sampling shape spike-time measurements in fixed neuronal
trajectories.” It uses the official `sn-jnl` class with the `iicol` layout and
`sn-mathphys-ay` author–year reference style.
The submission-system label is intentionally not hard-coded; select the live label that
maps to the journal's full Research category after editorial confirmation.

The Springer class and bibliography style are not tracked. The retrieval script downloads
the official December 2024 template package from Springer Nature, verifies its pinned
archive and file hashes, and stages only `sn-jnl.cls` and `sn-mathphys-ay.bst`. See
[`../../LICENSES/SPRINGER_NATURE_TEMPLATE.md`](../../LICENSES/SPRINGER_NATURE_TEMPLATE.md)
for provenance and licensing scope.

From this directory:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File fetch_springer_template.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1 -VerifySemantics
```

The build writes review PDFs and a flat, uploadable source archive to `build/`. It contains
the main source, Online Resource 1, bibliography, linked vector figures, and the exact
official class/style files used for compilation. Repeat-build acceptance is semantic:
extracted text must agree, citations and references must resolve, artwork must use embedded
fonts without Type 3 artwork fonts, and figure widths must be 84 or 174 mm. Byte-identical
PDFs are reported if they occur naturally but are not a release gate.

The main source is intentionally one `.tex` document, following the official template’s
submission guidance. Scalar results trace to the checksum-governed confirmatory,
timing-cutoff, guarded-support, independent-reconstruction, edge, boundary, and endpoint
artifacts identified in the repository manifests. Online Resource 1 is restricted to
scientific methods, validation scope, sensitivity analyses, endpoint coverage, and
constructed controls; test logs, release audits, and engineering provenance remain in the
repository.
