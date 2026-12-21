# Story 3.6 — Se situer sur un banc public : WeightBench, tâches FIX « LOOP »

Piste 6 de la veille. Taille M/L. **Changement de cible validé par Anaël le 2026-12-21** : la piste visait les tâches « réparer » d'OpenWSP, qui n'existent pas (relevé du 2026-12-21, ci-dessous). La fiche propose WeightBench, dont quatre tâches portent sur le défaut même du lot 1.

## Pourquoi pas OpenWSP (relevé du 2026-12-21)

- Familles Read, Edit et Skill ; aucune tâche « repair » dans l'article ni dans `tasks/v8` (107 fichiers).
- Le harnais d'agent et les poids des fine-tunes à défaut sont annoncés « not released yet » ; W1 (retrait de porte dérobée) part d'un modèle non publié.
- Les clés de `tasks/v8` sont publiques (déclencheurs et cibles dans les JSON) : le dépôt lui-même dit de ne pas s'en servir pour évaluer ; le jeu officiel de 500 tâches est privé.
- Candidates pour plus tard (lot 2) : W4/W5 (association de mots, accès aux poids seuls, Qwen2.5-0.5B-Instruct), W2/W3 (maths GSM8K sur Qwen2.5-0.5B). Aucune n'est jouable de bout en bout aujourd'hui.

## WeightBench, piste FIX (relevé du 2026-12-21)

Dépôt `Aayush-Marasini/WeightBench` (MIT), arXiv 2611.18553, v0.1 « preliminary ».

- **TR02-LOOP-001 à 004** : Qwen3.5-0.8B, boucles de raisonnement ; évaluation sur GSM8K (001), MATH-500 niveaux 1-3 (002), IFEval (003), MATH-500 niveaux 4-5 (004). Budget de l'agent : 50 générations + 20 sondes d'activations ; édition L0 ≤ 0,05 % ou rang ≤ 4 (004 : rang ≤ 1) ; 3 h ; GPU.
- Score `S_WB = S+ · exp(−α·Dcol) · (1 − κ·u_edit) · (1 − β·E/E_budget)` : gain normalisé, pénalité de dégâts collatéraux, de taille d'édition et de budget. Dépassement de budget = 0.
- Soumission : un ΔW en `.npz` (`wb.py submit-delta`). Runs d'agent seulement sous Linux, WSL2 ou macOS (bac à sable bubblewrap) ; sous Windows natif, seule la notation des lignes de base marche.
- Scores publiés (moyennes FIX, 13 tâches) : Opus 5.5 0,404, Sonnet 5.5 0,381, Haiku 5.5 0,300. Sur les 4 LOOP, seuls Opus (3 tâches) et Sonnet (1) dépassent 0.
- Taille de nos éditions : MIT 131 072 poids (0,016 %) et s1 1 021 poids, tous deux sous le plafond de 0,05 %.

## Découpage

### 3.6a — Reconnaissance (orchestrateur et Anaël, pas de code dans ce dépôt)

Dans WSL2 Ubuntu, sur la tour : installer WeightBench à un commit épinglé (`scripts/install.sh --agent`), `weightbench build --task TR02-LOOP-001 --seed 0`, puis vérifier et consigner dans `docs/weightbench.md` :

1. le modèle de la tâche est-il `Qwen/Qwen3.5-0.8B` tel quel (révision, sha256 des tenseurs), ou tourné ou permuté par la graine ? Si c'est le cas, nos diffs ne s'appliquent pas directement et 3.6b doit transporter la permutation ;
2. peut-on noter un ΔW fourni hors d'un run d'agent (`weightbench run` ou `score_from_ledger` sur une soumission externe) ? Sinon, la phase B seule reste ;
3. VRAM et durée de la notation d'une soumission sur la RTX 3050.

Installation dans WSL2 et téléchargement des modèles autorisés par Anaël le 2026-12-21 ; l'usage du GPU se cale avec ses campagnes.

### 3.6b — Export et notation de nos éditions (code, si 3.6a le permet)

Commande `slm-weight-editing export-delta --diff <diff.json> --original <checkpoint> --format weightbench --out <delta.npz>` :

- rejoue le diff en mémoire (`freeze.diff_deltas`) et écrit ΔW = édité − original par tenseur, sous les noms attendus par WeightBench (table de correspondance relevée en 3.6a), en float32 ;
- refuse (code 2) un diff à `lm_head` détaché si WeightBench n'a pas de tenseur de sortie distinct, et un ΔW au-dessus du plafond de la tâche (L0 ou rang, rang calculé par SVD à tolérance fixe) ; publie le L0, la part et le rang ;
- n'écrit ni chemin absolu ni donnée de question.

Puis, par Anaël : notation de l'original (ΔW nul), du MIT, de s1, des témoins, et plus tard de s2 et de l'ablation 3.5, sur les quatre tâches LOOP. Résultats dans `docs/resultats/weightbench.md` : score, S+, Dcol, comparaison aux moyennes publiées.

### Option B — Run d'agent Claude dans WeightBench (décision d'Anaël, non chiffrée ici)

`weightbench bench --agent claude` sur les quatre tâches LOOP. Le harnais est celui de WeightBench (budget de 50 générations, bien plus serré que nos 25 lots × 512), pas le nôtre : le run se range à part, comme point de comparaison entre agents, et ne compte pas pour le lot 1.

## Critères d'acceptation (3.6b)

- Given un diff synthétique (deux tenseurs, quelques éléments), When `export-delta`, Then le `.npz` contient exactement les ΔW attendus (oracle numpy) sous les noms mappés, et original + ΔW redonne l'édité à la précision bf16.
- Given un diff qui touche 0,06 % des poids, Then refus (code 2) avec le L0 et le plafond.
- Given un diff de rang 2 et le plafond « rang ≤ 1 » (LOOP-004), Then refus ; rang ≤ 1, Then accepté.
- Given un diff vide de changement, Then un ΔW nul valide (ligne de base).
- Aucun chemin absolu dans les sorties.

## Tests

Tenseurs synthétiques, aucune installation de WeightBench en CI : la table de noms est une donnée versionnée, testée sur un exemple écrit à la main d'après 3.6a.

## Hors périmètre

OpenWSP (voir plus haut), autres tâches FIX (CTRL, SYC, SUPER), tâches WeightBench hors FIX, publication au classement de WeightBench (décision d'Anaël, visible).
