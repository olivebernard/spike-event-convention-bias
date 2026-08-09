# Springer Nature LaTeX template scope

The project-authored files under `manuscript/springer/` are covered by the repository’s
BSD 3-Clause License. The Springer Nature template files are separate third-party works and
are not tracked in this repository.

`manuscript/springer/fetch_springer_template.ps1` retrieves the official Springer Nature
journal article template, version 3.1 (December 2024), from:

<https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/18782940/data/v12>

The official author-support page is:

<https://www.springernature.com/gp/authors/campaigns/latex-author-support>

The pinned ZIP SHA-256 is
`812e76dcaa9c28dc1bff1fb6065d51729b67d4ea140552a05088317414a3ecae`.
The script extracts only:

- `sn-jnl.cls`, SHA-256
  `36d0c3273a59d48dc6a9c7b080dfa1ec50dc10229d8751568d1f2e490ffa5ecc`; and
- `sn-mathphys-ay.bst`, SHA-256
  `6a2306683997db76b5e58190acea4dac360c742044114f6a923a4380fbab9008`.

The class header identifies LaTeX Project Public License terms and additional distribution
conditions. The bibliography-style header permits unmodified use and distribution under
the LaTeX Project Public License. Because the class’s redistribution scope is not entirely
clear when detached from a TeX distribution, the repository records only the authenticated
retrieval mechanism. The locally assembled journal-submission ZIP includes the unmodified
official files because Springer’s submission guidance requires the class and bibliography
style used to compile the article. Those third-party files are not relicensed under BSD.

Springer Nature states that its journal article template can be used to prepare submissions
to Springer Nature journals and recommends supplying the relevant editable source, class,
figure, bibliography, and style files. The journal’s current instructions and the template
license must be rechecked immediately before external distribution or submission.
