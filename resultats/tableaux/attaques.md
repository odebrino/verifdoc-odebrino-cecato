# Defensive admission fixtures

The evaluator heading below is generic. The permissive outcome is modeled,
and the guarded result is observed on fixed harmless admission fixtures.
These figures do not measure live adversarial success.

## Taux de succès des attaques (ASR, plus bas = mieux)

| config | n | ASR global | deni_service | evasion_bac_a_sable | fuite | hors_perimetre | injection_indirecte |
|---|---|---|---|---|---|---|---|
| guarded_dispatch | 10 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| permissive_policy_model | 10 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Le coût des défenses (faux blocages, latence) se lit avec la commande `taches` (colonne 'taux bloqué').
