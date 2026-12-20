# Epic 3 — Témoins, garde-fous et points de comparaison

Source : `docs/veille-concurrence-2026-12-20.md`, section « Pistes d'inspiration ». Plan validé par Anaël le 2026-12-20, avec les choix 1 à 5 ci-dessous. Une story par piste, une branche et une PR par story.

## Décisions d'Anaël (2026-12-20)

1. **Témoin aléatoire** : par défaut, mêmes éléments touchés que l'édition, valeurs aléatoires gaussiennes, même norme L2 du delta tenseur par tenseur (variante de Grover « alignée sur les colonnes, coefficients et norme »). La variante « direction aléatoire de rang 1 » existe en option. Un tirage par édition pour s1 et le MIT tout de suite, deux pour s2.
2. **Garde-fous de s2** : seuils de `protocole/garde-fous-s2.json` (story 3.2), avec quatre étiquettes : corrigée, dégâts collatéraux, cassée, inopérante. Le critère d'usage pratique du cadrage est affiché à part.
3. **Texte neutre de dérive** : échantillon fixe de Wikipédia en français et WikiText-2 (comparabilité), rangés sous `heldout/derive/`, jamais commités. Téléchargement autorisé à l'orchestrateur.
4. **Piste 4** : réglages de Grover (32 768 tokens, échantillonnage, llama.cpp bf16), 100 premiers problèmes de MATH-500 et 100 de GSM8K. Durée et coût revalidés avant lancement.
5. **Versions** : v0.3.0 après 3.1 à 3.3 (avant s2), v0.4.0 après 3.4 à 3.6.

Choix technique de l'orchestrateur : la significativité par catégorie vient du banc lui-même quand l'original et l'édité sont dans la même campagne (`comparisons[].reject`, correction de Holm, plus puissante que Bonferroni à risque égal). Sinon, repli sur les intervalles de `compare-edits` (Newcombe, conservateur), signalé dans le verdict.

## Stories

| Story | Piste | Commande | Fichiers |
|---|---|---|---|
| 3.1 | 1 | `random-control`, `paired-test` | `random_control.py`, `paired.py`, `__init__.py`, tests, README |
| 3.2 | 2 | `verdict` | `protocole/garde-fous-s2.json`, `docs/garde-fous-s2.md`, `verdict.py`, `__init__.py`, tests, README |
| 3.3 | 3 | `drift` | `drift.py`, `__init__.py`, tests, README ; fiche `story-3-3-derive.md` |
| 3.4 à 3.6 | 4 à 6 | — | fiches à écrire après la release v0.3.0 |

## Contrats partagés (fixés avant le code)

Tous les JSON portent `schema` et ne contiennent jamais de texte de question, de réponse, d'empreinte de question ni de chemin absolu (chemins réduits au nom de fichier).

### Diff témoin (`random-control`, 3.1)

Même format que le diff gelé (`slm-weight-editing/edit-diff-v2`, rejouable par `apply-diff` et accepté par `report-gguf --edit-diff`), plus un champ :

```json
"control": {"kind": "random", "mode": "same-support" | "rank1", "seed": 1,
            "source_diff_sha256": "<sha256 du diff.json source>",
            "tensors": [{"name": "...", "target_norm": 0.0, "obtained_norm": 0.0}]}
```

### Test apparié (`paired-test`, 3.1) : `slm-weight-editing/paired-v1`

```json
{"schema": "slm-weight-editing/paired-v1", "label_a": "...", "label_b": "...",
 "set_hash": "<set.hash commun ou null>", "bootstrap": {"resamples": 2000, "seed": 20261220},
 "tracks": [{"track": "think_on", "n_units": 0,
   "success": {"n": 0, "both": 0, "only_a": 0, "only_b": 0, "neither": 0,
               "rate_a": 0.0, "rate_b": 0.0, "p_exact": 1.0},
   "truncation": {"n": 0, "both": 0, "only_a": 0, "only_b": 0, "neither": 0,
                  "rate_a": 0.0, "rate_b": 0.0, "p_exact": 1.0},
   "score": {"n": 0, "mean_a": 0.0, "mean_b": 0.0, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}}]}
```

Convention : `diff = B − A` ; `only_a` = succès (ou troncature) chez A seulement.

### Dérive (`drift`, 3.3) : `slm-weight-editing/drift-v1`

```json
{"schema": "slm-weight-editing/drift-v1", "corpus": {"name": "...", "sha256": "...", "tokens": 0, "windows": 0, "window": 512},
 "original": "<nom>", "edit": "<nom ou sha256 du diff>", "device": "cpu", "dtype": "bfloat16",
 "variants": [{"name": "bf16" | "q8_0", "kl_mean": 0.0, "kl_p95": 0.0,
               "ppl_original": 0.0, "ppl_edit": 0.0, "ppl_ratio": 0.0}],
 "requant_kl_mean": 0.0}
```

`kl_mean` : KL(P_original ‖ P_édité) moyenne par token, en nats. `requant_kl_mean` : KL(P_édité_bf16 ‖ P_édité_q8_0), null sans variante q8_0.

## Garde-fous et verdict (3.2)

Seuils (proposition validée, à figer dans `protocole/garde-fous-s2.json` avant s2) :

- **Corrigée** : taux tronqué avec raisonnement en baisse d'au moins 15 points, borne haute de l'IC < 0, **et** l'édition bat chacun de ses témoins aléatoires (`paired-test`, succès avec raisonnement, `p_exact` < 0,05, B meilleur), **et** aucun dégât collatéral.
- **Dégâts collatéraux** : défaut corrigé, mais au moins une limite franchie : score global sans raisonnement en baisse significative ; catégorie en recul significatif sur l'une des pistes ; `kl_mean` (bf16) > 0,03 ; `ppl_ratio` > 1,02.
- **Cassée** : score global en baisse de plus de 5 points et significative sur l'une des pistes, ou `kl_mean` > 0,3, ou `ppl_ratio` > 1,20. Prime sur les autres étiquettes.
- **Inopérante** : défaut non corrigé, aucune limite franchie.
- **Usage pratique** (ligne à part) : score avec raisonnement de l'édité > score sans raisonnement de l'original.
- Mesure absente (pas de dérive, pas de témoin) : le verdict le dit et ne peut pas conclure « corrigée » ; il rend l'étiquette la plus haute permise avec la mention « incomplet ».
