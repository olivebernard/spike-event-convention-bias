# Confirmatory convention-label blinding

**Status:** complete; blinded review and independent unblinding audit passed
**Freeze time:** 2026-07-29T23:24:20.7060466Z  
**Seed:** 13016

Before any confirmatory cell artifact or quantitative table was inspected, the
eight frozen convention identifiers were ranked by the ascending hexadecimal
value of

```text
SHA256(UTF8("13016|" + convention_id))
```

and assigned opaque identifiers `K01` through `K08`. The committed mapping
payload is a UTF-8, 191-byte, compact JSON object whose keys are convention IDs,
whose values are `Kxx` aliases, whose keys are sorted lexicographically, and
which has no trailing newline. It has SHA-256
`210148c96aec6fc02111d2da2b4c9c296c76e4dcd4ee933fb1f6fee97a5e5a84`.
The mapping itself is withheld from the blinded conclusion reviewer. The
immediately preceding PowerShell attempt used an unavailable hexadecimal helper
and yielded null hashes; it was rejected before a mapping existed. The corrected
mapping above supersedes it.

The analysis must:

1. apply frozen classification and denominator rules without consulting semantic
   convention labels;
2. emit a blinded pairwise table using only `Kxx` identifiers for the independent
   conclusion reviewer;
3. demonstrate that a convention-label permutation leaves classifications,
   denominators, and numeric estimands invariant;
4. record the blinded review in `validation/BLINDED_CONCLUSION_REPORT.md`;
5. disclose the mapping and interpret named conventions only after that report is
   immutable, in `validation/UNBLINDING_REPORT.md`.

This is operational blinding of the conclusion stage, not a claim that the
software executing event definitions lacks their semantic identifiers.

The byte-level serialization sentence above was added after unblinding to make
the already committed digest independently reconstructible. It does not change
the mapping algorithm, payload, digest, aliases, analysis, or review chronology.
