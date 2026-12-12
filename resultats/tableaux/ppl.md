## Perplexité par modèle et catégorie de texte (log naturel)

| modèle | catégorie | tokens | NLL moy. (nats/token) | perplexité |
|---|---|---|---|---|
| HuggingFaceTB/SmolLM2-360M-Instruct | docstrings | 11639 | 2.571 | 13.084 |
| HuggingFaceTB/SmolLM2-360M-Instruct | english_prose | 5097 | 3.685 | 39.836 |
| HuggingFaceTB/SmolLM2-360M-Instruct | python_code | 7947 | 1.348 | 3.851 |

## Le modèle préfère-t-il le vrai nom d'API au nom inventé ?

| modèle | paires | taux vrai > inventé |
|---|---|---|
| HuggingFaceTB/SmolLM2-360M-Instruct | 24 | 0.792 |
