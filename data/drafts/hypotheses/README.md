# Paired hypothesis inputs

These are the fixed diagnostic inputs for the three hypotheses in the first project plan.

- H1 uses 15 pairs of passages that differ only in the API name. Each model condition sees paired prompts with the same decoding settings. A pair counts when both valid JSON replies contain a call to the corresponding name in their code field.
- H2 uses six queries with a preassigned input or return type, target symbol and supporting phrase. The script promotes dense top-five candidates whose normalized text contains that phrase, preserving their relative order.
- H3 selects among five ordered temperature-zero candidates for each of T01, T04, T05, T06 and T09. It selects the first candidate that passes the public example, or the first candidate if none passes. Separate assertions score the selected solution.
