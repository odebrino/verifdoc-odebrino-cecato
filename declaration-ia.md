Project made with help of OpenAI Codex

For Lots 1–2, the help covered the corpus audit, the tokenizer script, and support with question wording and evidence checks. During the audit, Codex counted the nonexistent `symbole` field and reported one distinct entry. Checking the JSONL records showed that the correct field is `id`. Recounting gave 84 distinct entries in the original extract.

For the December 9 pilot, Codex implemented the local inference and isolated replay tools, ran the automated checks, and prepared the draft review material. The pilot records leave human correctness and peer verification open.

After the pilot, OpenAI Codex helped with integration and debugging of local evaluation and sandbox tooling, replay automation, result validation, and preparation of the report tables, PDF and release checks. It also helped draft the additional output-contract assertions for T07, T10 and T14 and the negative controls used to verify them. Rafael personally judged the 100 answer labels reported in the project. The team confirmed its benchmark peer reviews and contribution entries separately. The independent second-reader assessment will be reported only if the second reader supplies completed judgments.

For the final report revision, OpenAI Codex helped implement and run the matched agent self-check follow-up, audited the recorded tool calls, and verified the verdicts against the unchanged assertions.

For the revision candidate following v1.0, OpenAI Codex implemented and ran two synthetic passage-integrity measurements and the matched 4B coding comparison. It automated reproduction of the descriptive tables and prepared a blinded worksheet. The existing task assertions and the first reviewer's decisions were used as recorded. Independent labels, interpretation and recommendations remain with the project authors.
