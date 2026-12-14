## Perplexité par modèle et catégorie de texte (log naturel)

| modèle | catégorie | tokens | NLL moy. (nats/token) | perplexité |
|---|---|---|---|---|
| HuggingFaceTB/SmolLM2-135M | docstrings | 11639 | 2.760 | 15.795 |
| HuggingFaceTB/SmolLM2-135M | english_prose | 5097 | 3.989 | 53.983 |
| HuggingFaceTB/SmolLM2-135M | french_prose | 20699 | 2.874 | 17.706 |
| HuggingFaceTB/SmolLM2-135M | python_code | 7947 | 1.537 | 4.652 |

## Le modèle préfère-t-il le vrai nom d'API au nom inventé ?

| modèle | paires | taux vrai > inventé |
|---|---|---|
| HuggingFaceTB/SmolLM2-135M | 24 | 0.750 |
