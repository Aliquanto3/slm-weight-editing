---
status: review
story: fix
title: L'audit voit aussi la forme NFKC du texte
---

# Correctif : l'audit voit aussi la forme NFKC du texte

Contrat : CAP-9 de `SPEC.md`, fiches 2.6 et 2.9. Correctif de sécurité, sans nouvelle règle.

## Constat

`audit_transcript.py` compare des noms et des motifs au texte tel qu'il est écrit. Python, lui,
normalise chaque identifiant en NFKC (PEP 3131) : deux graphies que NFKC confond désignent le même
nom pour l'interpréteur, mais pas pour l'audit.

## Correction

`_variants(text)` rend, après les variantes existantes (texte brut, puis échappements décodés) et
dans le même ordre, la forme `unicodedata.normalize("NFKC", …)` de chacune, sans doublon. Chaque
point d'entrée réunit déjà les constats de toutes les variantes : une variante de plus ne peut
qu'ajouter des constats.

## Effets acceptés

- Constats en plus, côté sûr : une chaîne littérale que NFKC rend égale à un nom protégé est
  signalée, même si le système de fichiers ne la confondrait pas avec ce nom.
- Coût : au plus deux passes de plus, seulement si NFKC change le texte. Un texte ASCII garde ses
  variantes et ses constats exacts.

## Critères

1. Un nom lié au journal puis employé sous une graphie que NFKC ramène au même identifiant donne
   `etat-seance`, de même pour un échappement dont le décodage produit une telle graphie.
2. Les mêmes graphies de `subprocess` (`python-hors-lanceur`), `globals()` et `builtins`
   (`obfuscation`) donnent leur constat ; une redéfinition de `open` sous cette forme annule
   l'exemption des lectures.
3. Fuzz à graine fixe : chaque gabarit garde au moins les constats de sa forme ASCII.
4. Un texte ASCII : mêmes variantes et mêmes constats qu'avant.
5. Garde-fous inchangés : `test_audit_transcript.py`, `test_durcissement_frontieres.py`,
   `test_espace_lecture.py`, `test_audit_decode.py`.

Tests : `tests/test_audit_nfkc.py`.

## Revue

### Passe 1 (2026-12-21, SHA revu f47017a, CI absente)

Branche à jour de `origin/main` (aucun rebase), non poussée : pas de CI de branche. Tests du
correctif échoués sur l'ancien code (8 sur 13), verts sur le nouveau ; garde-fous verts.

- Nit, low, second avis 1 : test ASCII qui reprend la formule de `_variants`. Rejeté : il compare
  à l'ancienne formule (critère 4, variantes inchangées) et les constats attendus sont écrits en dur.
- Nit, low, second avis 2 : terme compact `torch` sous une graphie NFKC non testé. Corrigé : cas
  ajouté au test paramétré (échoue sur l'ancien code).
- Nit, low, second avis 3 : coût doublé sur un texte que NFKC change. Rejeté : effet accepté par la
  spec, croissance linéaire mesurée (taille x4, temps x4,7 contre x4,4 en ASCII), et le crochet
  refuse au-delà de son échéance.
- Nit, low, revue : seuil de temps (5 s) dans le fuzz, sans objet de complexité (90 petits textes,
  0,07 s). Corrigé : retiré, pour la stabilité sur les exécuteurs lents.
- Complexité : 0 constat.
