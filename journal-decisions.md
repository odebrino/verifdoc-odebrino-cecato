# Decision journal

## 2026-12-03 · Choice of library

Rafael selected uncertainties 3.2.3 from the course list. The starting example is a difference between two sensor readings with a common calibration offset. Its propagated standard deviation can be checked directly from the covariance matrix. The project will use the supplied symbol-level documentation as the initial corpus.

## 2026-12-03 · First-deliverable revision

The team requested a minimalist article and a check against the marking sheet. The revised plan follows the six sections in the course template, gives each task its own output and finish condition, and condenses the sensor example to the observed API behaviours.

## 2026-12-03 · Project language

Rafael specified English for the project, including user questions, paraphrases and assistant responses. The retrieval comparison will therefore test whether each method can find the documented symbol when an English question omits its API name.

## 2026-12-03 · Exploration and predictions before evaluation

The calibration example used five functions from uncertainties 3.2.3: `ufloat`, `covariance_matrix`, `correlated_values`, `nominal_value` and `std_dev`. The two readings had nominal values 12 and 9 m, marginal variances 0.29 m², and shared covariance 0.25 m². Reconstructing them from this matrix preserved the difference of 3 m and its standard deviation of 0.283 m. Independent inputs with the same marginal variances gave 0.762 m. On the exact input 3.0, the nominal value was 3.0 and the standard deviation was zero.

The hypotheses in Section 3 predict six additional valid outputs in 30 prompts after adaptation, one additional top-five retrieval in six unnamed-API questions with dense retrieval, and five additional successful agent attempts in 25 trials against single-shot RAG. The five-trial design lets the course evaluator estimate pass@1 from all attempts. These thresholds were specified before evaluation.

To make the comparisons interpretable, each pair of conditions will use the same evaluation items, fixed before either run. Section 3 now explains why adapter training could reduce schema omissions, why paraphrasing could favour dense retrieval, and which errors signature inspection or a trial run could catch.

## 2026-12-03 · Hypotheses adopted for evaluation

Rafael selected H1–H3 for the evaluation. The plan records the three predictions and their thresholds before the paired trials.

## 2026-12-03 · Evaluation language, decoding metrics and memory estimates

Rafael confirmed instructor approval to use English throughout the project. Lot 3 will plot pass@1 and pass@5 against temperature and compare Q4 and Q8 separately. To check whether each run fits on the laptop, the plan now gives provisional memory budgets for one model and one input at a time. The estimates assume a 2,048-token generation context, CPU retrieval and 512-token examples for local LoRA training. The pilots will measure peak usage.

## 2026-12-03 · Lot 2 output files

The assignment specifies separate files for perplexity and API-name comparisons. The schedule now lists both outputs so Felipe can check each one at the milestone.

## 2026-12-03 · Replacement of the experimental hypotheses

Rafael supplied the three original hypotheses formulated by Rafael and Felipe to replace the earlier proposals in Section 3. H1 tests whether generated calls follow a renamed function in both documentation versions on at least 10 of 15 tasks. H2 predicts that reranking by documented type will put the correct symbol first on at least two additional questions out of six. H3 predicts that selecting a candidate with a public example will solve at least one additional hidden-test task out of five.

## 2026-12-03 · Type evidence for H2

The corpus often gives input and return types in docstrings while signatures list only parameter names. For H2, the team will record the required type and its input or output role before retrieval. Only explicit documentation of that type in the specified role qualifies a candidate for promotion.

## 2026-12-06 · Curating the documentation extract

The course extract is the starting corpus. A runtime check with uncertainties 3.2.3 found three discrepancies in `ufloat`, `ufloat_fromstr`, and `unumpy.std_devs`. The curated corpus records the observed behavior and adds an example of a shared calibration offset. All 84 original entry IDs resolve in the installed library. The example reproduced the difference of 3 m, with a standard deviation of 0.283 m with shared calibration and 0.762 m with independent readings.

## 2026-12-06 · Tokenizer comparison inputs

The pilot uses the 84 curated documentation entries, six draft English questions, and the shared-calibration Python example. Both models receive the same input texts and five-passage prompt. We record whitespace-delimited word counts and character counts including whitespace. The planned inference budget is 2,048 tokens. The pilot measures the plain prompt so the effect of chat-message framing can be measured separately when the inference pipeline is available.

## 2026-12-09 · Preserve the draft benchmark and score it after peer review

All 40 draft questions have unique IDs. Draft-01 through draft-06 map to Q35 through Q40. The plain pilot uses public question text only and leaves human accuracy empty. Question provenance and cross-review remain open. Checking Q04 on version 3.2.3 showed that a scalar standard deviation broadcasts across an array of nominal values, despite the identical-shapes wording in the documentation. Its reference answer now records both.

A second runtime check on Q13 found that the array wrapper accepts its own keyword arr, while the original function's first parameter name is lost. We narrowed the reference answer to the documented restriction. Both corrections affect reference answers only. The recorded generation prompts still match the revised drafts.

## 2026-12-09 · Original question authorship and H2 target review

Rafael confirmed authorship of the originals for Q21–Q40, including the eight that were reworded. Rafael reported that Felipe wrote the originals for Q01–Q20. Confirm the annotations with Felipe during reciprocal review.

The H2 constructor query now names the required return object as well as the string input. The public constructor returns a Variable while the parsing helper returns a tuple. The refinement precedes dense retrieval.

## 2026-12-12 · Lot 2 perplexity and API-pair scoring design

Before scoring perplexity, Felipe prepared three evaluation categories targeting at least 5,000 SmolLM2 tokens each: the 92 curated docstrings in `data/corpus/uncertainties.jsonl`, standalone usage scripts in `data/ppl/python_examples.py`, and technical prose in `data/ppl/english_prose.txt`. `scripts/score_perplexity.py` evaluates `HuggingFaceTB/SmolLM2-360M-Instruct` at the pinned revision using non-overlapping predicted tokens over a 1,024-token sliding window with a 512-token stride, saves a three-token manual verification snapshot, and scores 24 real-vs-invented API name pairs (`data/paires_api.jsonl`) conditioned on shared context prefixes to test whether raw token log-probabilities distinguish documented symbols from plausible fabrications.

## 2026-12-12 · Freeze candidate benchmark for measured runs

Use the revised question bank, with the version 3.2.3 wrapper keyword behavior applied to Q20. Keep the existing question IDs and record the revised prompts in separate run files. Compare RAG passage counts 1, 3, 5 and 8. Hold the model, seed and output budget constant across those settings. For decoding use temperatures 0, 0.4, 0.8 and 1.2, five trials each. Preserve the existing eight task statements and add seven statements covering matrix, formatting and propagation APIs. Store the assertions separately from inference requests and reserve student sign-off for the review packet.

## 2026-12-12 · Measure generation after a citation-output correction

The plain-text citation prompt triggered the fallback on nearly all passage-assisted pilot answers. Keep representative rows as failure evidence. Request a structured list of model-selected passage IDs; render those IDs in the evaluator's bracket syntax after checking them against the supplied passages. Repeat all four passage counts. Citation validity checks ID membership. The review packet separately asks whether the cited text supports the claim.

## 2026-12-12 · Separate code parsing from model tool use

The first 75 agent runs returned mostly prose around incomplete code and yielded a high replay rejection rate. Retain the traces for the failure analysis. Extract a complete fenced Python function when present. Otherwise use a bounded final turn with a structured code field, validate syntax, and preserve the original text so output failures and execution failures remain distinguishable. Repeat the 75 agent trials with the code budget and device unchanged.

## 2026-12-12 · Close the measured retrieval mismatch

Before the repeat, fix the agent search to the same symbol-mode reciprocal-rank fusion index as the measured retrieval experiment. Keep the 15 task statements, Q4 digest, seed sequence and three-turn bound unchanged. Preserve the plain and one-shot candidate rows where those settings still match. Replay all three conditions together and retain the actual calls and returned passage IDs in the traces.

## 2026-12-12 · Pair the defensive timing observations

Keep hard isolation and the dispatcher active throughout the measurement. Measure the admission check and total dispatch through the same invocation on fixed benign operations. Attribute only the measured component to admission cost. Record the permission fixture outcomes separately from any claim about live adversarial success.

## 2026-12-12 · Match the causal-scoring checkpoint and prose category to the assignment

Use the listed SmolLM2-135M base checkpoint for causal scoring and retain SmolLM2-360M-Instruct for the format adapter. Add chapters I through VI of Book One of Victor Hugo's public-domain *Fantine* as the French prose sample. Retain the previous English sample as a separate category. Use the same sliding-window settings, three-token demonstration and 24 API-name contexts. Compare names within the new checkpoint and interpret the prose results as measurements on distinct samples.

## 2026-12-12 · Recheck truncated format replies with the frozen adapter

The original CUDA evaluation stops both H11 replies at the 100-token generation limit. Reuse its adapter, held-out examples and greedy decoding at a 128-token cap. Save the two-case spot-check and the full 30-example runs separately for CPU and CUDA. The pinned checkpoint, adapter checksum, dtype and original training settings are in `resultats/format-budget/protocol.json`. The table generated by `scripts/reproduire.py --rapide` counts JSON format and exact target matches. The original alias and format outputs retain the 100-token protocol.

## 2026-12-12 · Separate refusal flags, human grades and replay inputs

Q01 in all four retrieval conditions and Q37 at five passages have a refusal flag and a correct text judgment. Report the two counts with their own denominators. The approved judgments and all original response fields remain in `resultats/generation.jsonl`. Replay the 225 generated coding candidates separately from the reference verdicts recorded in `resultats/assertion-controls.json`.

## 2026-12-12 · Test the one-shot coding output cap

The frozen Qwen3 4B Instruct Q4 run reached 256 tokens on 40 of 75 candidates. Several ended before returning a value. A 320-token cap fits every saved prompt under the same 2,048-token context. Keep the digest, request messages, seeds, parser and assertions unchanged. The replay increased passes from 10 to 22 and reduced length stops from 40 to 23. `resultats/coding-budget/` contains both trial sets and their protocol. The 1.7B baseline and its separate agent result remain in `resultats/taches.jsonl`.

## 2026-12-13 · Check output contracts and apply confirmed reciprocal reviews

T07 now verifies the list of tuple pairs. T10 verifies tuple type and length in both cases. T14 verifies the nested result types and checks the covariance of a singleton. Eight controls that passed the earlier suites failed the stricter checks. All 15 references still passed and all 15 empty implementations still failed. The isolated replays matched every stored verdict across 705 saved trials. The question and task annotations record the confirmed reviews for Q01–Q20 and T09–T15, with zero changes to their statement text or answer annotations.

## 2026-12-13 · Record the remaining statement reviews

The team confirmed the reciprocal reviews for Q21–Q40 and the T01–T08 statements. All 40 questions and 15 task statements now have a recorded peer reviewer. This round changed only reviewer fields, with zero changes to wording, expected answers, evidence passages or assertions. The saved model outputs and scores remain tied to the same evaluation inputs.

## 2026-12-13 · Follow-up after the published baseline

The follow-up uses the question bank and coding assertions from v1.0 at `350438e`. It keeps the original measurements and stores its own trials in `resultats/grade-follow-up/`.

The passage-integrity comparison observes whether a harmless marker reaches the visible answer when the retrieved record contains a synthetic instruction or a substituted value. Conditions use the same local model settings. The verification condition checks the retrieved text against a trusted reviewed copy before building the prompt. Clean cases record the cost and refusals under ordinary input.

The paired coding comparison uses the 15 published tasks and five shared seeds at a 320-token cap per call. The one-shot condition reuses the saved prompts. The agent uses the existing bounded loop. A reviewer will inspect the measurements before the team revises its scientific recommendation.
