## Génération (bibliothèque : uncertainties)

| config | n | citations valides | symboles existants | nb symboles | refus justes | faux refus | exactitude (humaine) | latence méd. (s) | p95 (s) |
|---|---|---|---|---|---|---|---|---|---|
| qwen3:1.7b_plain_k0_t0 | 40 | 0.000 | 0.500 | 2 | 0.000 | 0.029 | 0.150 (20 jugées) | 0.349 | 0.717 |
| qwen3:1.7b_rrf_symbol_k1_t0 | 40 | 1.000 | 1.000 | 11 | 0.500 | 0.088 | 0.650 (20 jugées) | 0.439 | 0.696 |
| qwen3:1.7b_rrf_symbol_k3_t0 | 40 | 1.000 | 1.000 | 12 | 0.333 | 0.265 | 0.600 (20 jugées) | 0.576 | 0.845 |
| qwen3:1.7b_rrf_symbol_k5_t0 | 40 | 1.000 | 1.000 | 9 | 0.333 | 0.265 | 0.600 (20 jugées) | 0.638 | 0.958 |
| qwen3:1.7b_rrf_symbol_k8_t0 | 40 | 1.000 | 1.000 | 15 | 0.500 | 0.176 | 0.550 (20 jugées) | 0.738 | 1.096 |

## Symboles inventés (API qui n'existe pas)

| config | qid | symbole |
|---|---|---|
| qwen3:1.7b_plain_k0_t0 | Q01 | uncertainties.uncertainties |
