# Garde-fous de la séance s2

Les seuils sont dans `protocole/garde-fous-s2.json` (schéma `slm-weight-editing/guardrails-v1`, fixés le 2026-12-20, séance visée `s2`). Ils sont commités avant la séance pour qu'aucun chiffre ne puisse être ajusté après avoir vu le résultat. La commande `verdict` ne contient aucun seuil : elle lit ce fichier et en publie le sha256 dans sa sortie. Changer un seuil change l'empreinte, donc la trace.

## Origine des seuils

- `kl_mean` bf16 > 0,03 (dégâts) : plafond de KL mesuré sur `embedding.in`.
- Tous les autres (baisse de 0,15 du taux tronqué, p < 0,05 contre les témoins, score en baisse de plus de 0,05, `kl_mean` > 0,3, `ppl_ratio` > 1,02 et > 1,20) : proposition validée par Anaël le 2026-12-20.

## Règles

Mesures : `compare-edits` (A = original, B = édité), `paired-test` contre chaque témoin aléatoire (A = témoin, B = édité), `drift` (variante bf16), et, si l'original et l'édité sont dans la même campagne, le `summary.json` du banc.

- **Défaut corrigé** : le taux tronqué avec raisonnement baisse d'au moins 0,15 et la borne haute de l'IC de la variation est < 0.
- **Témoin battu** : sur le succès avec raisonnement, `p_exact` < 0,05 et l'édité fait mieux que le témoin (`only_b` > `only_a`). Chaque témoin fourni doit être battu.
- **Limites de dégât** : baisse significative du score global sans raisonnement ; recul significatif d'une catégorie sur l'une des pistes ; `kl_mean` bf16 > 0,03 ; `ppl_ratio` bf16 > 1,02.
- **Limites de casse** : score global en baisse de plus de 0,05 et significative sur l'une des pistes ; `kl_mean` bf16 > 0,3 ; `ppl_ratio` bf16 > 1,20.

Étiquettes, dans cet ordre de priorité :

1. cassée prime sur tout ;
2. dégâts collatéraux : au moins une limite de dégât franchie, que le défaut soit corrigé ou non (un dégât sans bénéfice n'est pas « inopérant ») ;
3. corrigée : défaut corrigé, chaque témoin battu, aucune limite franchie, et toutes les mesures présentes (au moins un témoin et la dérive) ;
4. inopérante : aucune limite franchie et le défaut non corrigé ou non attribuable (témoin absent ou non battu, dérive absente) ; dans ce dernier cas `complete` vaut faux et `missing` le dit.

Significativité par catégorie : `reject` du banc (correction de Holm) si `--summary` est fourni, sinon borne haute de l'IC de Newcombe < 0 de `compare-edits`, signalé comme source plus conservatrice. Avec `--summary`, la comparaison du banc se fait contre le meneur, qui peut être l'original ou l'édité : le verdict en déduit le sens. Une catégorie où le meneur n'est aucun des deux retombe sur Newcombe, et `category_source` vaut alors « mixte ».

L'usage pratique (score avec raisonnement de l'édité > score sans raisonnement de l'original) est affiché à part et n'entre pas dans l'étiquette.

## Lancer

```
uv run slm-weight-editing verdict --compare <compare-edits>.json --control <paired>.json \
  [--control <autre-paired>.json] --drift <drift>.json --label s2-claude \
  [--summary <campagne>/summary.json --edit-tag <tag> --original-tag <tag>]
```

`compare-edits` doit avoir reçu les scores du banc, l'original en A et l'édité en B (`--edit-a <original> --diff-b <diff.json> --summary <summary.json> --tag-a <original> --tag-b <édité>`, ou deux `--summary`) : sans section `bench`, `verdict` sort en code 2. Une catégorie présente d'un seul côté compte comme mesure absente (`complete` faux, jamais « corrigée »).

Sortie : `models/verdicts/<label>.json` (`slm-weight-editing/verdict-v1`) et `.md`. Code 0 si le verdict est rendu, 2 pour une entrée invalide (schéma inattendu, fichier illisible, tag absent ; rien n'est écrit).
