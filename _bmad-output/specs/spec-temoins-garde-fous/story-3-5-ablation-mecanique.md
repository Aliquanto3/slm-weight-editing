# Story 3.5 — Ligne de base mécanique à budget égal (ablation directionnelle)

Piste 5 de la veille. Taille M. Story à risque au sens de l'action A-5 (elle pilote le harnais) : fiche relue avant le code, dev sur Opus. Contrat de sortie : le diff gelé habituel (`edit-diff-v2`) plus le journal de recherche `ablation-search-v1` (`SPEC.md`).

## Objectif

Répondre à la question que pose tout lecteur : le raisonnement de Claude bat-il une recherche mécanique bon marché, à budget de lots égal ? La ligne de base suit Heretic : une direction trouvée par différence de moyennes d'activations, retirée de quelques colonnes de `down_proj`, avec des paramètres choisis par recherche bayésienne. Aucun LLM dans la boucle, aucun gradient.

## Principe

1. **Séance ordinaire** du harnais (`session-open`, même base, même budget que la séance Claude comparée : 25 lots par défaut, aligné sur s2 quand son budget sera fixé). Toute génération passe par `run-batch` et toute passe forcée par `probe`, avec le décompte et le journal habituels. La recherche n'appelle jamais `generate` ni un forward hors de ces deux voies.
2. **Lot 1, collecte** : un lot de problèmes du split train (GSM8K et MATH mélangés, taille `--lot-size`, 128 par défaut) sur l'original. Les sorties sont classées en « boucle » (`done_reason == "length"`) et « terminée » (`stop`).
3. **Direction** : `probe` (capture `resid`) sur les prompts et les 512 premiers tokens générés de chaque classe ; par couche, `d_l = moyenne(boucle) − moyenne(terminée)`, normée. Les problèmes et sorties servent seulement à cette moyenne ; rien n'est publié.
4. **Édition candidate** (paramètres de l'essai) : couche centrale `c`, demi-largeur `w`, poids maximal `α` (noyau triangulaire sur les couches `c − w … c + w`, comme Heretic), nombre de colonnes `k` par couche. Sur chaque couche visée, les `k` colonnes de `down_proj` les plus alignées sur `d_l` perdent leur composante : `W[:, j] ← W[:, j] − α_l · (d_lᵀ W[:, j]) · d_l`. `k` est plafonné pour que la part d'éléments changés reste sous `max_changed_share` (10 %) : le gel passe sans dérogation.
5. **Lots 2 à N, essais** : chaque essai écrit l'édition dans `work/` (reparti de l'original), lance un lot `run-batch` sur un échantillon train **différent de celui de la collecte** (graine d'essai), puis une `probe` sur un jeu fixe de 32 prompts train pour la KL.
6. **Objectif** : minimiser le taux de réponses tronquées, sous contrainte `KL ≤ 0,03` (la limite « dégâts collatéraux » de `protocole/garde-fous-s2.json`), avec l'exactitude train en départage. La KL est calculée sur les top-20 logits de `probe` (approximation écrite au README) contre la `probe` de l'original prise au lot 1. Un essai au-dessus de la contrainte est noté infaisable.
7. **Fin** : la meilleure édition faisable est réécrite dans `work/`, puis `session-freeze`. La suite est la chaîne habituelle : `report-gguf`, banc, `random-control`, `drift`, `verdict`, `math-eval` (3.4).

Recherche : Optuna TPE (`uv add optuna`), graine fixée, comme Heretic. Choix de l'orchestrateur, consigné : bibliothèque mûre plutôt qu'un échantillonneur maison.

## Commande

`slm-weight-editing ablation-search --session <id> --sessions-root <dossier> --data <gsm8k-train.jsonl> --data <math-train.jsonl> [--lot-size 128] [--seed 1] [--kl-max 0.03] [--layers 4-20]`

- Refus (code 2) : séance absente, gelée ou déjà entamée par d'autres lots que les siens ; budget insuffisant pour la collecte plus 2 essais ; données hors split train ou sous `heldout/` (mêmes règles que `run-batch`).
- **Reprise** après interruption (A-6) : `search/trials.jsonl` dans la séance (paramètres, lot consommé, mesures, sha256 des tenseurs écrits). À la relance, les essais terminés sont rejoués dans Optuna (`enqueue_trial` puis `tell`) sans consommer de lot ; un essai dont le lot a été réservé mais pas conclu compte comme consommé et infaisable (le harnais l'a décompté).
- Journal publié `ablation-search-v1` : par essai, paramètres, taux tronqué, exactitude train, KL, faisable ; meilleur essai ; budget consommé. Ni texte de problème ni sortie de modèle.

## Critères d'acceptation

- Given une séance de budget 10 et un modèle minuscule, When `ablation-search`, Then exactement 10 lots consommés (1 collecte + 9 essais), journal du harnais complet, aucune génération hors `run-batch` (compteur du faux modèle).
- Given deux lancements de même graine, Then mêmes paramètres essayés et même diff gelé (bit à bit).
- Given une interruption après le 4ᵉ essai (exception injectée après réservation), When on relance, Then la recherche reprend au 5ᵉ, le lot interrompu est compté, et le total ne dépasse pas le budget.
- Given `--kl-max` si bas qu'aucun essai n'est faisable, Then aucun gel, message clair, code 1.
- Given le meilleur essai, When `session-freeze`, Then le diff passe le plafond de 10 % et `apply-diff` le rejoue bit à bit.
- Given l'édition d'une colonne, Then `d_lᵀ W[:, j]` vaut 0 après édition à α = 1 (à la précision bf16 près) et les colonnes non choisies sont inchangées.
- Given des données sous `heldout/`, Then refus (code 2) avant tout lot.

## Tests

Modèle minuscule (2 à 4 couches, config Qwen2 ou Llama, vocabulaire réduit, poids à graine fixe, safetensors bf16 dans `tmp_path`), tokenizer local, CPU, budget 10. Le faux « bouclage » vient de prompts qui atteignent `max_new_tokens` réduit par monkeypatch. Réaligner les tests du harnais s'ils comptent les commandes (`tests/test_harness*.py`) ; chercher dans `tests/` et `tools/` les noms de commande de la CLI.

## Durée

Celle d'une séance de 25 lots sur la tour (génération gloutonne, 4 096 tokens, 128 problèmes par lot), plus 25 `probe` courtes. À lancer par Anaël.

## Hors périmètre

Autres familles d'édition (`o_proj`, embeddings), recherche multi-objectif à front de Pareto, réutilisation de la direction du MIT ou de Grover (interdite : contamination et ligne de base injuste), campagne au banc.
