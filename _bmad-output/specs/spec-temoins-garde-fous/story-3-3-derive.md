# Story 3.3 — Dérive hors banc (KL et perplexité)

Piste 3 de la veille. Taille S/M. Contrat de sortie : `drift-v1` dans `SPEC.md`.

## Objectif

Mesurer ce que le banc ne voit pas : de combien la distribution de l'édité s'écarte de l'original sur un texte neutre, en bf16 et après passage en Q8_0 des tenseurs touchés (ce qui part dans le GGUF Ollama).

## Commande

`slm-weight-editing drift --original <checkpoint> --edit-diff <diff.json> --corpus <fichier.txt> [--corpus ...] [--window 512] [--max-windows 200] [--variants bf16,q8_0] [--device auto|cpu|cuda] [--out models/derive/<nom>.json]`

- L'édition est rejouée en mémoire sur l'original (`freeze.replay_tensors` / `diff_deltas`), sans écrire de checkpoint. Les diffs témoins de 3.1 s'y passent tels quels.
- Variante `q8_0` : chaque tenseur touché de l'édité passe par `q8_0.quantize_q8_0` puis `dequantize_q8_0` (même intermédiaire que `report_gguf.quantize_tensor`), le reste en bf16. Limite écrite dans le README : les tenseurs non touchés ne sont pas requantifiés, la mesure isole l'effet de l'édition.
- Corpus : texte brut UTF-8, tokenisé sans gabarit de conversation, découpé en fenêtres disjointes de `--window` tokens, au plus `--max-windows` ; sha256 des fichiers concaténés publié. Le corpus est une donnée d'évaluation : la commande avertit (sans refuser) s'il n'est pas sous `heldout/`.
- Forward forcé (teacher forcing) sous `torch.inference_mode()`, dtype du checkpoint, sans conversion implicite. Appareil : même règle que `run-batch` (`auto`, `cpu`, `cuda` refusé sans GPU).
- Calcul par token : KL(P_o ‖ P_e) en float32 à partir des log-softmax ; moyenne et 95e centile ; perplexité de chacun ; `requant_kl_mean` = KL(P_e_bf16 ‖ P_e_q8_0).
- Sortie JSON `drift-v1` et résumé Markdown à côté (même nom, `.md`). Ni texte du corpus, ni chemin absolu.

## Critères d'acceptation

- Given un original et un diff vide de changement réel (édité = original), When `drift`, Then `kl_mean` = 0 (à 1e-6) et `ppl_ratio` = 1.
- Given un diff qui modifie une ligne d'embedding, When `drift`, Then `kl_mean` > 0 et le JSON respecte `drift-v1` (clés, types).
- Given `--variants bf16,q8_0`, When `drift`, Then deux variantes et `requant_kl_mean` non nul ; Given `--variants bf16`, Then `requant_kl_mean` est null.
- Given `--device cuda` sans GPU, Then refus clair (code 2), rien d'écrit.
- Given un corpus plus court qu'une fenêtre, Then erreur claire (code 2).

## Tests

Modèle minuscule créé dans le test depuis une config (`LlamaConfig` ou `Qwen2Config`, 2 couches, vocabulaire réduit, poids aléatoires à graine fixe, sauvegardé en safetensors bf16 dans `tmp_path`) et tokenizer minimal construit localement : aucun téléchargement, CPU seulement. Diffs construits avec les fonctions de `freeze` (ou le format écrit à la main comme dans `test_freeze.py`).

## Hors périmètre

Téléchargement et préparation du corpus (fait par l'orchestrateur sous `heldout/derive/`), seuils (story 3.2), requantification de tous les tenseurs.

## Revue

### Passe 1 (2026-12-20, SHA revu 38cc2a1, CI absente : branche non poussée, la CI trois OS jugera avant fusion)

- Important · medium · second avis 1 · corrigé : la variante q8_0 était arrondie en bf16 (écart du même ordre que l'erreur Q8_0, `kl_mean` q8_0 et `requant_kl_mean` biaisés). Calcul en float32 par défaut (`--compute-dtype float32|checkpoint`), `dtype` = dtype de calcul, `variant_states` testé (Q8_0 déquantifié identique bit à bit, montée bf16 exacte).
- Important · medium · second avis 2 · corrigé : test « cuda sans GPU » rouge sur un poste GPU ; `harness._cuda_available` remplacé par monkeypatch.
- Nit · low · second avis 3 · rejeté : `_check_tied` est une limite de la route GGUF de `report-gguf` ; le modèle HF mesure correctement une édition d'`embed_tokens` non liée. Écart documenté au README.
- Nit · low · second avis 4 · corrigé : `tokens` garde son sens (tokens lus, contrat `drift-v1`) ; le Markdown publie les positions scorées, README explicite n − 1.
- Nit · low · second avis 5 · corrigé (README) : mémoire (float32 doublé, trois copies des tenseurs touchés, trois matrices fenêtre × vocabulaire), `--device cpu` pour un 2 Md.
- Nit · low · second avis 6 · corrigé en partie : erreurs de chargement du tokenizer et du modèle encapsulées en code 2 avec le seul nom du dossier ; rejeté pour stdout, qui affiche le chemin donné par l'utilisateur comme `compare-edits` (seuls les JSON et Markdown publiés sont sans chemin).
- Nit · low · second avis 7 · corrigé : oracle numpy indépendant (float64) sur un modèle à sorties piquées : `kl_mean`, `kl_p95`, perplexités ; le test vérifie que KL(édité ‖ original) s'écarte de plus de 5 %, donc qu'une inversion du sens échouerait.
- Nit · low · second avis 8 · rejeté : déjà écrit au README (refus en code 2 d'un diff à `lm_head` détaché), précisé.
- Revue propre : restauration de l'état entre variantes (copie en place sur les tenseurs du `state_dict`, qui partagent le stockage, original rechargé en fin) et poids liés (un `embed_tokens` lié édite aussi la sortie) vérifiés ; aucun texte du corpus dans les sorties. Complexité : 0 constat (une passe par fenêtre, mémoire bornée par fenêtre).