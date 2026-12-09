Project made with help of OpenAI Codex

For Lots 1–2, the help covered the corpus audit, the tokenizer script, and support with question wording and evidence checks. During the audit, Codex counted the nonexistent `symbole` field and reported one distinct entry. Checking the JSONL records showed that the correct field is `id`. Recounting gave 84 distinct entries in the original extract.

For the December 9 pilot, Codex implemented the local inference and isolated replay tools, ran the automated checks, and prepared the draft review material. The pilot records leave human correctness and peer verification open.
