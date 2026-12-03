# Decision journal

## 2026-12-03 · Choice of library

Rafael selected uncertainties 3.2.3 from the course list. The starting example is a difference between two sensor readings with a common calibration offset. Its propagated standard deviation can be checked directly from the covariance matrix. The project will use the supplied symbol-level documentation as the initial corpus.

## 2026-12-03 · First-deliverable revision

The team requested a minimalist article and a check against the marking sheet. The revised plan follows the six sections in the course template, gives each task its own output and finish condition, and condenses the sensor example to the observed API behaviours.

## 2026-12-03 · Project language

Rafael specified English for the project, including user questions, paraphrases and assistant responses. The retrieval comparison will therefore test whether each method can find the documented symbol when an English question omits its API name.

## 2026-12-03 · Exploration and predictions before evaluation

Codex read the supplied entries for `ufloat`, `covariance_matrix`, `correlated_values`, `nominal_value` and `std_dev`, then exercised the five functions in Python with uncertainties 3.2.3. The two readings had nominal values 12 and 9 m, marginal variances 0.29 m², and shared covariance 0.25 m². Reconstructing them from this matrix preserved the difference of 3 m and its standard deviation of 0.283 m. Independent inputs with the same marginal variances gave 0.762 m. On the exact input 3.0, the nominal value was 3.0 and the standard deviation was zero.

The AI-drafted hypotheses in Section 3 predict six additional valid outputs in 30 prompts after adaptation, one additional top-five retrieval in six unnamed-API questions with dense retrieval, and five additional successful agent attempts in 25 trials against single-shot RAG. The five-trial design lets the course evaluator estimate pass@1 from all attempts. These thresholds were specified before evaluation.

Rafael selected the three drafted hypotheses for the plan. To make the comparisons interpretable, each pair of conditions will use the same evaluation items, fixed before either run. Section 3 now explains why adapter training could reduce schema omissions, why paraphrasing could favour dense retrieval, and which errors signature inspection or a trial run could catch.

## 2026-12-03 · Hypotheses adopted for evaluation

Rafael asked that Section 3 present H1–H3 as the hypotheses the team will test. The separate AI-use declaration records how the initial predictions were drafted.
