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
