---
status: review
---

# Fix : audit en temps linéaire (`_without_read_lines`, `sed -i`, `getattr`)

Trois chemins quadratiques de `src/slm_weight_editing/audit_transcript.py` faisaient dépasser le délai du crochet (refus à tort, fail-closed) sur un contenu Write de quelques dizaines de ko : liaisons de noms protégés tous distincts (`j{i} = "journal.jsonl"`), `'sed ' * n` sur une ligne qui nomme l'état de séance, `getattr(` suivi d'espaces.

## Correctif (aucun constat perdu)

- `_without_read_lines` : index des mots `\w+` maximaux par ligne (`\bN\b` équivaut à « N est un mot de la ligne » quand N n'a que des caractères `\w`) ; caches par ligne du verbe d'écriture et des mots du reste `_read_line_rest(need_read=False)` ; verdict une fois par nom (`bad`), liaison i effacée si un autre emploi existe et `bad ⊆ {i}`. `rests` (sauts) inchangé, avec `need_read=True`. Un nom lié hors `\w` (marque combinante, U+00B7) n'est jamais exempté : sa ligne de liaison reste comptée (décision de revue, passe 1). Plus strict que l'ancienne forme, jamais plus laxiste, et linéaire ; l'ancien repli par regex (`_only_read_elsewhere`) relançait un balayage de toutes les lignes par liaison (58 s à 200 ko), et `\b` y est incohérent (après U+0301, il exige un caractère `\w` à la suite).
- `_write_verb(text) -> bool` remplace `_WRITE_VERB.search` (booléen seulement) : la regex perd ses alternatives `sed`/`perl`, testées par tronçon sans `|;&` (premier `\bsed\b` puis `\s-i` après lui ; premier `\bperl\b` puis `\s-[a-z]*i`).
- `_DYNAMIC_EXEC` : `\bgetattr\s*\([^,()]+,` au lieu de `\bgetattr\s*\(\s*[^,()]+,` (même langage, même `group(0)`).

## Tests

`tests/test_audit_lineaire.py` : anciennes formes copiées telles quelles comme oracle (égalité stricte, sauf une liaison d'un nom hors `\w` gardée là où l'ancienne l'effaçait : seul écart admis, vérifié ligne à ligne) ; corpus nommé (liaisons simples, répétées, distinctes, écriture, lecture, `print`, `[(Path(j), l) for l in open(j)]`, `bindings=False`, Unicode, NFKC, préfixes `j1`/`j_1`) ; équivalence aléatoire à graine fixe (3 000 textes pour `_without_read_lines`, 20 000 pour `_write_verb` et `_DYNAMIC_EXEC`, même `span` et `group(0)`) ; temps sur le modèle de C7 (50 ko puis 200 ko, rapport < x8) pour cinq pires cas (dont des liaisons distinctes de noms hors `\w`).

Écart à la fiche : limite absolue de 2 s (x3 en CI) au lieu des 0,5 s de C7. Tout texte de 200 ko coûte déjà ~0,35 s à `check_code_content` sur le poste de dev ; les cas « liaisons distinctes » et « ligne citant k noms liés » analysent en plus des milliers de lignes par l'AST (0,50 et 0,62 s au repos). L'ancienne forme prenait 31 s (liaisons distinctes) à plus de 90 s à 200 ko : la limite et le rapport x8 l'attrapent.

## Revue

### Passe 1 (2026-12-20, SHA revu 42a1b55, CI absente)

CI non lancée (consigne : ni push ni PR) ; garde-fous exécutés en local. Base à jour (`origin/main` = parent, pas de rebase).

- Important, medium, second avis : repli `_only_read_elsewhere` quadratique pour un nom lié hors `\w` (`j{i}` + U+0301 : 3,9 s à 50 ko, 58,6 s à 200 ko). Corrigé : un tel nom n'est jamais exempté, repli supprimé (0,32 s puis 1,22 s). Tests d'équivalence adaptés (seul écart admis : liaison gardée).
- Important, medium, second avis : test de temps sans liaisons de noms hors `\w`. Corrigé : cas `liaisons-hors-w` (50 ko puis 200 ko, même rapport, même limite) ; `x\u0301y` ajouté aux noms aléatoires pour exercer l'écart.
- Nit, low, second avis : seuil x8 contre un rapport mesuré ~x4. Rejeté : même seuil que C7, un chemin quadratique donne x16 ; le resserrer rendrait le test instable sur les runners partagés.
- Pre-existing, low, revue : tests C7 (`test_durcissement_frontieres.py`, limite 0,5 s hors CI) en échec sur un poste chargé, à l'identique avec le code de `main` (0,52 à 0,86 s). Reporté : sans effet en CI (x3).
