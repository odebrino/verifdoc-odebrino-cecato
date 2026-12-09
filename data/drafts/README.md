# Drafts for Lot 1

`questions-rafael.jsonl` contains 20 candidates covering all six required question types. Review the wording, expected answers, evidence, and origin before adding selected entries to the evaluation dataset. `verifie_par` records Felipe's cross-review when it takes place.

`questions-felipe.jsonl` contains Felipe's 20 candidate questions (`Q01`–`Q20`, `auteur: "B"`) covering all six required question types and complementing Rafael's set. `verifie_par` records Rafael's cross-review when it takes place.

`taches-rafael.jsonl` contains Rafael's eight coding tasks with their English statements, useful API symbols, and proposed difficulty labels. Each task needs Rafael's hidden Python assertions in `tests` before it is added to `data/taches.jsonl`. Felipe's cross-review is recorded in `verifie_par` once it has taken place.

Rafael's original draft-01 through draft-06 now have IDs Q35 through Q40, respectively. Q21 through Q34 retain their existing IDs. All 40 IDs across the two draft files are unique. On 9 December Rafael confirmed that he wrote the originals of Q21–Q40, including Q33–Q40 before their wording was revised. All 20 carry the origin label humain. Rafael also reports that Felipe wrote the originals of Q01–Q20. With that assumption, the 40-question set needs zero replacements for origin. Felipe’s source rows currently say ia_relue on all 20. Reconcile those labels with Felipe at the next cross-review before freezing the data. The files are still candidates for cross-review.
