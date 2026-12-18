# SwiGLU numerical checks

The early E5 MLP study explored how activation choice affects a mixed difference on four inputs. It included GELU and ReLU. Those exploratory runs are not part of the reported SwiGLU checks.

For the manuscript, use the [verification guide](../../REPRODUCE.md). Run the following command from the repository root with Python 3.12 and the pinned NumPy version.

~~~sh
python icml2027/verify.py --skip-pdf
~~~

The verifier runs [swiglu_checks.py](../../icml2027/swiglu_checks.py) in a temporary directory. It checks all 15,625 inputs for one decoder and compares 40 mixed differences with the archived measurements in [swiglu_bound_compare_results.jsonl](swiglu_bound_compare_results.jsonl). The older scalar bound in that file is used for comparison. The paper reports the regrouped coordinate recurrence.

The scripts in this directory support the scaling and gap analysis. To avoid overwriting reference data, use the verifier above. See [Appendix D](../../icml2027/swiglu_protocol.tex) for the budgets and the distinction between margin and mixed difference.
