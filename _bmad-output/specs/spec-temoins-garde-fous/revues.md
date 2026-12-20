# Revues de l'epic 3

## Story 3.1 — témoin aléatoire et McNemar apparié

### Passe 1 (2026-12-20, SHA revu a03f963, CI absente au moment de la revue)

- Second avis (Haiku) : 1 medium, 6 low.
- Revue (Opus), correctifs dans dcf21e3 :
  - medium retenu : le bloc englobant du mode rank1 n'avait pas de plafond ; refus (code 2) au-delà du `max_changed_share` du diff source (10 % par défaut), test au plafond réel ;
  - low retenus : `score` et `success` requis, `seed` entier ≥ 0 et score booléen refusés, `unmatched_a` / `unmatched_b` publiés par piste, plusieurs graines par (question, piste) refusées, valeur non finie après arrondi refusée, graine négative refusée ;
  - écartés : tenseur entièrement arrondi (inatteignable en same-support), double arrondi float64 → float32 → bf16 (négligeable pour un témoin).
- Reste à vérifier lors d'une vraie campagne : `report-gguf --edit-diff` de bout en bout sur un témoin.
- Constat Important restant : aucun.

## Story 3.3 — dérive hors banc

### Passe 1 (2026-12-20, SHA revu 38cc2a1, CI absente au moment de la revue)

- Second avis (Haiku) : 2 medium, 6 low.
- Revue (Opus), correctifs dans 80caa47 (4410f99 après rebase) :
  - medium retenus : variante Q8_0 arrondie en bf16 (calcul en float32 par défaut, `--compute-dtype`), test CUDA dépendant du poste (monkeypatch) ;
  - low retenus : positions scorées publiées, mémoire documentée, erreurs de chargement en code 2 sans chemin, oracle numpy indépendant qui verrouille le sens de la KL ;
  - écartés : contrôle `tie_word_embeddings` (limite propre au GGUF, documentée), chemin sur la sortie standard (comme `compare-edits`).
- Constat Important restant : aucun.

## Story 3.2 — garde-fous et verdict

Règles précisées par l'orchestrateur avant le code (cas que SPEC.md laissait ouverts) : dégâts collatéraux dès qu'une limite de dégât est franchie, défaut corrigé ou non ; une édition sans témoin ou sans dérive mesurée ne peut pas être « corrigée » (inopérante, `complete` faux).

### Passe 1 (2026-12-20, SHA revu 5ca4156, CI absente au moment de la revue)

- Second avis (Haiku) : 2 medium, 4 low.
- Revue (Opus), correctifs dans 52d4e7d :
  - medium retenus : catégorie présente d'un seul côté ou sans intervalle comptée comme mesure absente (jamais « corrigée ») ; tests de contrat sur les vraies sorties de `compare_summaries`, `paired_tracks` et `drift` ;
  - low retenus : témoin mal formé en code 2, témoin sans paire compté absent, nom de fichier seul dans les erreurs, source « mixte » signalée, doc de `compare-edits --summary`.
- Constat Important restant : aucun.
