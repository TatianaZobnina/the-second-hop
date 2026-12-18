# How the proof took shape

[Русский](RESEARCH_HISTORY.ru.md) · [Project overview](README.md) · [Counterexamples and corrections](RESEARCH_SETBACKS.md)

This account of *Sharp Margins for Two-Hop Pointer Chasing in Softmax Transformers* draws on Tatiana Zobnina’s recollections and the project files available on 18 December 2026.

## Why preserve the process?

The project produced a mathematical result about transformer margins and a record of how a researcher used several generations of AI models to turn a broad question into statements that an independent proof checker can verify.

One decision illustrates the process. To isolate the role of smoothness, the comparison in Theorem 2 holds the attention head, embedding, and readout fixed. This makes it possible to compare different function classes on exactly the same input representation. Readers can follow the argument from the [statement](icml2027/model_and_main_results.tex) through the [mathematical proof](icml2027/one_head.tex) to the [Lean theorem](Math/AttentionHead/OneHeadComparison.lean).

## Human and model contributions

The author supplied the following account of who did what. Model names and versions are recorded as she reported them. They have not been checked against service logs. The stages overlapped, and no quantitative shares of the work were measured.

| Stage | Contributor | Contribution |
|---|---|---|
| Research direction | Tatiana Zobnina | Chose the theoretical foundations of modern neural networks as the broad area of inquiry. |
| Late October to early November 2026 | ChatGPT | Narrowed that direction to a specific research problem. |
| Initial mathematical formulation | Tatiana Zobnina with Opus 5.5 | Developed the initial problem statement and mathematical model. |
| Main Lean formalization | Luna 6.0 | In the author’s assessment, produced most of the Lean proof work. |
| Finalization | Tatiana Zobnina with Astra 6.3 | Completed the result and prepared its presentation. |

Throughout the project, Zobnina chose which questions to pursue, requested a line-by-line comparison of assumptions with the manuscript, questioned the tightness of the bounds and their relevance to large networks, and initiated counterexample searches and an independent review.

The manuscript’s [AI Disclosure Statement](icml2027/statements.tex) describes how generative tools, including OpenAI Codex, contributed to mathematical arguments, experiments, programming, and writing. The available records do not establish which model produced each idea or line of code.

## What Git preserves

The earliest commit already contains substantial formal work. The dates record when versions were saved. They cannot establish when an idea first occurred.

The hashes below identify commits in the original local development repository. This edition starts with a separate history. Use the [artifact checksums](REPRODUCE.md) to identify the files in this snapshot.

| Date in 2026 | Commit | Milestone |
|---|---|---|
| 7 December | `4ed3b37` | Earliest Lean project snapshot in Git |
| 15 December | `505d9a7` | Proofs, SwiGLU estimates, experiments, and manuscripts |
| 16 December | `6fa5900` | Tighter recurrence obtained by regrouping terms |
| 16 December | `a3865b9` | Polynomial-size ReLU construction and one-layer upper bound |
| 16 December | `f3a38f0` | Comparison of three classes sharing one attention head |
| 16 December | `670d589` | Generalization to arbitrary labelings |
| 16 December | `c255837` | Manuscript with AI disclosure and verification materials |

## What can be independently checked?

On 18 December the named Lean archive was built locally using a Mathlib cache. The checks covered 49 declarations from the paper and 17 additional audit files. Across these overlapping checks, 237 distinct declarations were inspected. The only reported axioms were `propext`, `Classical.choice`, and `Quot.sound`. The [README](README.md) links to the files and instructions.

Lean checks that the formal statements follow from the definitions and hypotheses. Comparing those definitions and quantifiers with the scientific question requires a separate reading. As of this account, a colleague had agreed to review the work. No independent report had been received.

This single case documents a collaborative process. It cannot establish success rates on other problems, rank the models, or show that any one of them could have completed the research autonomously. The sources and dependencies suffice to recheck the formal result. Reconstructing the discovery process would also require interaction logs and records of intermediate attempts.
