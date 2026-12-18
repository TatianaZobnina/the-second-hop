# The Second Hop

*Sharp Margins for Two-Hop Pointer Chasing in Softmax Transformers*

[Русский](README.ru.md) · [Proof index](PROOFS.md) · [Reproduce the results](REPRODUCE.md) · [Manuscript](arxiv/dist/Sharp-Margins-Zobnina.pdf) · [Lean proofs](publication/named/Sharp-Margins-Zobnina-Lean.zip) · [Research history](RESEARCH_HISTORY.md) · [Counterexamples and corrections](RESEARCH_SETBACKS.md)

**Tatiana Zobnina** · Independent researcher, Yekaterinburg, Russia · 18 December 2026

Given a table of values of a function π and a starting index s, a transformer must predict π(π(s)). The first lookup tells it where to look next. Even if it always predicts the right answer, how far ahead of the runner-up can it keep the correct score on **every** input?

This repository contains the manuscript, machine-checked proofs, and numerical investigations. The [research history](RESEARCH_HISTORY.md) describes how the author worked with several generative AI models. The [record of setbacks](RESEARCH_SETBACKS.md) traces how counterexamples changed the assumptions and the claims. All materials can be studied independently of any conference submission or arXiv posting.

## Main results

**Theorem 1 · A width-independent bound.** For causal softmax transformers without layer normalization, the worst-case margin is O(1/n²) at fixed depth, head count, and norm and derivative budgets. Here n is the number of table rows. The residual MLPs vanish at zero and have bounded first and second derivatives on prescribed balls. A two-layer SwiGLU family of width 5n attains this rate. See the [multilayer bound](Math/AttentionHead/RegroupMargin.lean) and the [limit for the construction](Math/AttentionHead/SwiGLULowerLimit.lean).

**Theorem 2 · What changes with the same attention head?** Fix the uniform head, embedding, and readout from the paper. For fixed positive budgets, the optimal margin is Θ(1/n²) for the smooth class and Θ(1/n) for the Lipschitz class. A polynomial-size ReLU network achieves the latter rate. See the [comparison of all three classes](Math/AttentionHead/OneHeadComparison.lean).

The [manuscript](arxiv/dist/Sharp-Margins-Zobnina.pdf) and the Lean theorem statements give the precise quantifiers and assumptions. The bounds use real arithmetic. Whether training on examples produces these solutions remains open.

## Materials

- [English manuscript](arxiv/dist/Sharp-Margins-Zobnina.pdf) · [TeX sources](icml2027/main.tex) · [PDF checksum](arxiv/dist/SHA256SUMS)
- [Standalone Lean project](publication/named/Sharp-Margins-Zobnina-Lean.zip) · [SHA-256 checksum](publication/named/SHA256SUMS). The archive includes instructions, a PROOFS.md index of 49 declarations, author attribution, and the Apache 2.0 license for the formalization.
- [Earlier mathematical model in Russian](formal_model/formal_model.tex) · [Lean sources](Math/AttentionHead/) · [Numerical investigations](experiments/)

## Mathematical audits

- [Polynomial ReLU construction](relu_polynomial_audit.md)
- [Regrouping D3–D6](swiglu_d4_transfer.md)
- [Appendix F and Lean](internal_review/appendix_f_lean.md)
- [Size of the SwiGLU bound](swiglu_bound_scale_review.md)
- [Early manuscript and Lean](article_lean_conformance_audit.md)

## Verify the proofs

Install Git and [elan](https://github.com/leanprover/elan). Run the following commands from the repository root or the extracted Lean project directory.

```sh
lake exe cache get
lake build
lake env lean icml2027/CheckClaims.lean
```

Lean and Mathlib are pinned to 4.35.0. The first build downloads dependencies. Verification requires no generative model. [CheckClaims.lean](icml2027/CheckClaims.lean) prints 18 statement types and the axiom dependencies of 49 declarations. Start with Appendices B and F to compare those statements with the manuscript.


## Reproduction and license

The [reproduction guide](REPRODUCE.md) covers all four tables, additional audits, and the preprint build. The [Apache 2.0 license](LICENSE) applies to the Lean formalization and accompanying project files in the named Lean archive. No separate license is granted here for the manuscript, data, or other materials. See [NOTICE](NOTICE).
