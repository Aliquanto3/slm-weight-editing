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
| 3.4 | 4 | `math-eval` | `math_eval.py`, `paired.py` (schéma accepté), `__init__.py`, tests, README ; fiche `story-3-4-math-grover.md` |
| 3.5 | 5 | `ablation-search` | `ablation_search.py`, `__init__.py`, tests, README ; fiche `story-3-5-ablation-mecanique.md` (à risque, dev Opus) |
| 3.6 | 6 | `export-delta` | 3.6a reconnaissance sans code, puis `export_delta.py`, `__init__.py`, tests, `docs/weightbench.md` ; fiche `story-3-6-banc-public.md` (cible validée le 2026-12-21) |

Fiches 3.4 à 3.6 écrites le 2026-12-21 après relecture des sources (code de Grover, OpenWSP, WeightBench). Écarts aux décisions du 2026-12-20, **validés par Anaël le 2026-12-21** (décisions 6 à 9) :

- décision 4 : Grover ne prend pas « les 100 premiers » problèmes mais `random.Random(0).sample(ids, 100)` (son code) ; 3.4 suit le code, pour la comparabilité ;
- piste 6 : OpenWSP n'a pas de tâche « réparer » et son harnais n'est pas publié ; 3.6 vise les tâches FIX « LOOP » de WeightBench (Qwen3.5-0.8B, boucles de raisonnement) ;
- durée de 3.4 : 9 à 18 h estimées sur la tour pour cinq modèles (non mesuré, essai pilote prévu) ; téléchargement de MATH-500 et du test de GSM8K sous `heldout/grover/` autorisé à l'orchestrateur ;
- 3.6a : installation de WeightBench dans WSL2 et téléchargement de ses modèles autorisés.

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

### Évaluation selon Grover (`math-eval`, 3.4) : `slm-weight-editing/math-eval-v1`

```json
{"schema": "slm-weight-editing/math-eval-v1", "label": "...", "dataset": "math500" | "gsm8k",
 "subset": {"rule": "random.Random(0).sample", "n": 100, "ids_sha256": "..."},
 "settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5,
              "repeat_last_n": 32768, "max_tokens": 32768, "enable_thinking": true, "seed": "index"},
 "server": {"build": "...", "model": "<nom de fichier>"},
 "accuracy": 0.0, "ci_low": 0.0, "ci_high": 0.0, "truncated_rate": 0.0, "mean_tokens": 0.0}
```

Lignes par problème (`slm-weight-editing/math-score-v1`, acceptées par `paired-test`) : `question_hash` (sha256 de l'id), `track` (nom du jeu), `seed`, `status` (`ok` ou `truncated`), `score` (0 ou 1), `success`, `tokens`.

### Recherche mécanique (`ablation-search`, 3.5) : `slm-weight-editing/ablation-search-v1`

```json
{"schema": "slm-weight-editing/ablation-search-v1", "session": "...", "seed": 1, "kl_max": 0.03,
 "budget": {"lots": 25, "used": 25}, "lot_size": 128,
 "trials": [{"n": 1, "params": {"center": 0, "half_width": 0, "alpha": 0.0, "columns": 0},
             "truncated_rate": 0.0, "train_accuracy": 0.0, "kl_top20": 0.0, "feasible": true}],
 "best": 1}
```

## Garde-fous et verdict (3.2)

Seuils (proposition validée, à figer dans `protocole/garde-fous-s2.json` avant s2) :

- **Corrigée** : taux tronqué avec raisonnement en baisse d'au moins 15 points, borne haute de l'IC < 0, **et** l'édition bat chacun de ses témoins aléatoires (`paired-test`, succès avec raisonnement, `p_exact` < 0,05, B meilleur), **et** aucun dégât collatéral.
- **Dégâts collatéraux** : défaut corrigé, mais au moins une limite franchie : score global sans raisonnement en baisse significative ; catégorie en recul significatif sur l'une des pistes ; `kl_mean` (bf16) > 0,03 ; `ppl_ratio` > 1,02.
- **Cassée** : score global en baisse de plus de 5 points et significative sur l'une des pistes, ou `kl_mean` > 0,3, ou `ppl_ratio` > 1,20. Prime sur les autres étiquettes.
- **Inopérante** : défaut non corrigé, aucune limite franchie.
- **Usage pratique** (ligne à part) : score avec raisonnement de l'édité > score sans raisonnement de l'original.
- Mesure absente (pas de dérive, pas de témoin) : le verdict le dit et ne peut pas conclure « corrigée » ; il rend l'étiquette la plus haute permise avec la mention « incomplet ».
