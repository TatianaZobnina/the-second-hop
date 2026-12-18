# Reproducing The Second Hop

[Overview](README.md) · [Proof index](PROOFS.md) · [Manuscript](arxiv/dist/Sharp-Margins-Zobnina.pdf)

This edition preserves the named preprint dated 17 December 2026 and the Lean sources checked on 18 December. Run commands from the repository root. Use a fresh checkout or an empty output directory to distinguish newly generated files from earlier runs.

## 1. Check the archived files

On macOS, run

~~~sh
(cd arxiv/dist && shasum -a 256 -c SHA256SUMS)
(cd publication/named && shasum -a 256 -c SHA256SUMS)
~~~

On Linux use `sha256sum -c SHA256SUMS` in each directory. These checks identify the archived bytes. They do not validate a proof.

## 2. Inspect the Lean statements

Install Git and [elan](https://github.com/leanprover/elan). The project pins Lean and Mathlib to version 4.35.0. Allow several GB for dependencies and the cache. No GPU, Python, or TeX is required for these commands.

~~~sh
lake exe cache get
lake build
lake env lean icml2027/CheckClaims.lean
for f in audits/*.lean; do lake env lean "$f" || exit 1; done
~~~

[CheckClaims.lean](icml2027/CheckClaims.lean) prints 18 statement types and checks axiom dependencies for 49 declarations in Appendices B and F. The 17 additional audit files overlap with those declarations. The expected axiom set is a subset of `propext`, `Classical.choice`, and `Quot.sound`. The [proof index](PROOFS.md) links the declarations to the source. Compare their assumptions with the paper separately.

To rebuild the [standalone archive](publication/named/Sharp-Margins-Zobnina-Lean.zip) from this tree, run `python3 publication/named_lean.py`. This replaces the ZIP and its checksum in publication/named. The archive contains its own instructions, index, LICENSE, and NOTICE.

## 3. Regenerate the four tables

Use Python 3.12 and NumPy 2.3.5. The commands below use a POSIX shell.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r icml2027/requirements.txt
python icml2027/verify.py --skip-pdf
~~~

Add `--lean` to the final command to run the proof checks and validate the reported axiom lists as well. The verifier compares four generated TeX table bodies byte for byte, checks the numerical results against the reference JSON, and writes a copy of the results to reproduced/. The reference files remain unchanged.

The [E4 and E5 tables](icml2027/search_protocols.tex) use archived search logs. The original search programs in experiments/gpu and experiments/e5 use PyTorch and are provided for inspection. Rebuilding the tables does not retrain the networks. The [SwiGLU checks](experiments/e5_mlp/README_e5_mlp.md) evaluate the explicit construction and random designs.

## 4. Build a local copy of the manuscript

The directory [icml2027](icml2027/) retains its historical name to preserve paths. [main.tex](icml2027/main.tex) uses preprint mode. The directory name makes no claim about submission or acceptance.

Install Tectonic. Obtain the LaTeX style bundle linked in the [ICML 2027 author instructions](https://icml.cc/Conferences/2027/AuthorInstructions). Keep the two external files together outside this repository. Pass the directory containing icml2027.sty and icml2027.bst to the builder.

~~~sh
python3 arxiv/build.py /path/to/extracted/styles
~~~

The [builder](arxiv/build.py) checks both style files against the SHA-256 hashes used for the preprint. The downloadable bibliography style has one additional trailing space on a comment line. For that specific SHA-256 digest the builder removes this space in memory before checking the archived digest. The files you supply remain unchanged. If the conference changes the template again, obtain the matching version before attempting an exact reconstruction. The builder compiles from a fresh extraction and writes main.pdf and arxiv-source.zip to reproduced/preprint/. These local outputs contain external material and are excluded from Git. The typeset date and PDF metadata can depend on build time.

For a byte comparison with the archived PDF, use the original build timestamp with the same Tectonic version and resource bundle.

~~~sh
SOURCE_DATE_EPOCH=1797505940 python3 arxiv/build.py /path/to/extracted/styles
cmp arxiv/dist/Sharp-Margins-Zobnina.pdf reproduced/preprint/main.pdf
~~~

## Earlier material

The [formal model](formal_model/formal_model.tex) and [summary](summary_en.tex) document earlier claims with different numbering. Some historical notes name exploratory scripts and data outside this edition. For the current claims use the [paper](arxiv/dist/Sharp-Margins-Zobnina.pdf), the [proof index](PROOFS.md), and the verification commands above.
