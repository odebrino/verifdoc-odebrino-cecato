## Recherche (questions avec preuve)

| config | n | rappel@1 | rappel@5 | rappel@10 | MRR |
|---|---|---|---|---|---|
| bm25_symbol | 34 | 0.735 | 0.941 | 0.941 | 0.819 |
| bm25_window | 34 | 0.647 | 0.941 | 0.971 | 0.759 |
| dense_symbol | 34 | 0.618 | 0.882 | 0.912 | 0.728 |
| dense_window | 34 | 0.559 | 0.882 | 0.941 | 0.697 |
| rrf_symbol | 34 | 0.794 | 0.971 | 0.971 | 0.858 |
| rrf_window | 34 | 0.706 | 0.971 | 0.971 | 0.810 |

## Rappel@5 par type de question

| config | comparaison | defaut | exception | parametre | reformulation |
|---|---|---|---|---|---|
| bm25_symbol | 1.000 | 0.857 | 1.000 | 1.000 | 0.857 |
| bm25_window | 1.000 | 0.857 | 1.000 | 1.000 | 0.857 |
| dense_symbol | 1.000 | 0.857 | 1.000 | 0.857 | 0.714 |
| dense_window | 1.000 | 0.857 | 1.000 | 0.857 | 0.714 |
| rrf_symbol | 1.000 | 0.857 | 1.000 | 1.000 | 1.000 |
| rrf_window | 1.000 | 0.857 | 1.000 | 1.000 | 1.000 |
