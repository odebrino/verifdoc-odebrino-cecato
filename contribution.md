# Contribution record

Each member maintains and signs their own entry. At each milestone, record the work completed, files and question or task IDs, peer reviews, decisions and relevant commits. The schedule in the plan describes intended responsibilities.

## Rafael Ode Brino

Draft for Rafael’s review and signature. His assigned role is A.

| Work recorded on the project branch | Evidence |
|---|---|
| Prepared the shared calibration example and curated the uncertainties 3.2.3 corpus. | `data/SOURCES.md`, `data/examples/shared_calibration.py` · 72cf58c, 670ef5c |
| Supplied twenty original question candidates, Q21–Q40, and eight coding-task statements, T01–T08. Rafael confirmed authorship of the original questions on 9 December. | `data/drafts/` · 62bffa0, bb4c7fe, ed69908, b8a9733 |
| Measured tokenization for both models and the budget for a five-passage prompt. | `scripts/compare_tokenizers.py`, `resultats/pilote/tokenisation.json` · 1c14a6d, b406aca, 4393b9d |
| The implementation for A’s work produced 40 plain responses, 160 decoding candidates, eight paired Q4/Q8 CPU measurements and an isolated replay runner. | `scripts/`, `src/verifdoc/sandbox.py`, `resultats/pilote/` · 56374d4, 4393b9d, 3ea28bf |

Rafael personally reviewed and confirmed the 100 answer correctness judgments, covering the same 20 questions in each of five configurations. See `resultats/generation.jsonl` and `resultats/tableaux/generation-evidence.tex`.

Rafael cross-reviewed Q01–Q20 and the statements for T09–T15 and manually reviewed all 30 held-out format examples. See `data/questions.jsonl`, `data/taches.jsonl` and `data/lora/test.jsonl`.

Hidden assertion authorship and reciprocal sign-off are pending.

## Felipe Cecato

The contribution record remains open for both signatures.

| Work recorded in the reviewed question branch | Evidence |
| --- | --- |
| Added and revised Q01–Q20. | `data/drafts/questions-felipe.jsonl` · `bc289c3`, `a7c2b1d` |
| Prepared the perplexity scorer, 24 API-name pairs, and scoring samples. | `scripts/score_perplexity.py`, `data/paires_api.jsonl`, `data/ppl/` · `6e8cc54` |
| Wrote the statements for T09–T15, as confirmed by their cross-reviewer. | `data/taches.jsonl` |

## Final integration

The final integration branch contains the evaluation bank, model measurements, bounded agent, isolated replay and report pipeline. Felipe's reciprocal reviews, the confirmation of assertion authorship and both contribution signatures are pending.
