# Paired experiment inputs

These December 9 drafts operationalize the team's three hypotheses. The generated question wording here is for separate diagnostics. Keep these records outside the 40-question benchmark. Rafael reviews the targets before a scientific run.

- H1 contains 15 pairs. Only the documented function name changes between the two passages. Keep the system message, task and decoding settings constant. Verify that held-out prompts, tasks and aliases are absent from Felipe's adapter training data, then record the matched outputs. The comparison counts tasks where both outputs call the corresponding name in their code.
- H2 contains six queries with a preassigned input or return type, target and supporting corpus fragment. Rafael checks whether each target is unique. Once the five dense hits per query exist, record type-role evidence for each candidate and apply the planned stable ordering. Report top-one hits before and after.
- H3 uses five difficult tasks. The current difficult A tasks are T01, T04, T05 and T06. Before any scores are inspected, freeze the five task IDs, public examples and five ordered candidate IDs per task. Keep the student-authored hidden assertions separate. If no candidate passes the public example, use the first candidate. The fifth task and verified examples remain open.
