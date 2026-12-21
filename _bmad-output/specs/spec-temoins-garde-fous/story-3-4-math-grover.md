# Story 3.4 — MATH-500 et GSM8K selon le protocole de Grover

Piste 4 de la veille. Taille M. Contrat de sortie : `math-eval-v1` dans `SPEC.md`. Code seulement : la campagne réelle (GPU, plusieurs heures) se lance par Anaël après validation de sa durée.

## Objectif

Donner à chaque édition (original, MIT, s1, témoins, puis s2 et l'ablation 3.5) un score directement comparable aux chiffres publiés par Grover sur Qwen3.5-0.8B, avec ses réglages exacts, en plus du banc français.

## Protocole de référence (relevé le 2026-12-21)

Source : dépôt `ajaygrover/weight-space-programming-stacking` (code MIT), `scripts/run_llama_eval.py`, `scripts/eval.py`, `runners/lane.sh`, et le billet. Préprint non relu par des pairs.

- **Jeux** : `HuggingFaceH4/MATH-500` split `test` (id = `unique_id`) ; `openai/gsm8k` config `main` split `test` (réponse = texte après `####`, virgules retirées).
- **Sous-ensemble** : 100 ids par jeu, `random.Random(0).sample(ids, 100)`, ordre d'origine conservé. Le billet écrit « first 100 », mais le code fait ce tirage : **on suit le code** (écart à la décision 4 du 2026-12-20, qui disait « 100 premiers », consigné ici ; l'intention était la comparabilité).
- **Message** : un seul message utilisateur, `problème + "\n" + "Please reason step by step, and put your final answer within \\boxed{}."`, pour les deux jeux ; pas de message système ; gabarit du GGUF (`--jinja`), `chat_template_kwargs: {"enable_thinking": true}`.
- **Serveur** : llama.cpp `llama-server` (build b11960 cité par Grover), GGUF **bf16**, `-ngl 99 -fa on --jinja --reasoning-format none --no-webui`, contexte `np × (32768 + 1024)`.
- **Requête** : `POST /v1/chat/completions`, `temperature 0.6`, `top_p 0.95`, `top_k 20`, `presence_penalty 1.5`, `repeat_last_n 32768`, `max_tokens 32768`, `seed` = indice du problème dans le sous-ensemble (0 à 99), identique pour tous les modèles. Une génération par problème.
- **Notation** : texte noté = `reasoning_content + content` ; tronqué si `finish_reason == "length"`, noté quand même sur le texte partiel.
  - MATH : dernier `\boxed{…}` (accolades équilibrées), `normalize_answer` (retire `\left`/`\right`, `\dfrac`→`\frac`, `\text{}`, `\frac{a}{b}`→`(a)/(b)`, espaces, séparateurs de milliers), égalité de chaînes ou numérique `|x − y| ≤ 1e-6 × max(1, |y|)`. Pas de `math-verify`.
  - GSM8K : dernier `\boxed` s'il est numérique, sinon dernier nombre (`-?\d[\d,]*(?:\.\d+)?`), même tolérance.
- **Chiffres publiés sur ces 100 problèmes de MATH-500** : base 6 %, MIT (Astra) 47 %, Opus seul 40 %, témoin aléatoire 20 %, empilement 55 %. GSM8K (100) : MIT 71, empilement 68. Aucun intervalle publié (McNemar exact seulement).

## Commande

`slm-weight-editing math-eval --server http://127.0.0.1:<port> --dataset math500|gsm8k --data <heldout/grover/…jsonl> --label <nom> [--concurrency 4] [--out models/math-eval/<label>-<dataset>.jsonl]`

- Lit un JSONL préparé (`{"id", "problem" ou "question", "answer"}`), refuse un fichier qui n'est pas sous `heldout/` (jeu d'évaluation, jamais lu par l'éditeur).
- Recalcule le sous-ensemble de Grover (`random.Random(0).sample`) sur l'ordre du fichier ; refuse (code 2) un fichier dont le nombre de lignes diffère du jeu source (500 ou 1 319) et publie le sha256 de la liste des ids retenus.
- Parle à un `llama-server` **déjà lancé par Anaël** ; ne lance ni serveur, ni téléchargement. Lit `/props` (build, nom du modèle) et le publie.
- Écrit une ligne par problème dès qu'il est noté (`id`, `seed`, `correct`, `truncated`, `tokens`, `finish`) : **reprise** après interruption en sautant les ids déjà présents si les réglages sont identiques (sha256 des réglages en tête de fichier), refus sinon. Ni texte de problème, ni sortie du modèle dans les fichiers publiés ; la sortie brute va, si `--keep-outputs`, dans un fichier à part sous `models/` (ignoré par git).
- Résumé `math-eval-v1` (JSON + Markdown) : exactitude avec IC de Wilson, taux tronqué, tokens moyens, réglages, build du serveur.
- Sortie compatible avec `paired-test` : ajouter le schéma de ligne `slm-weight-editing/math-score-v1` aux schémas acceptés par `paired.py` (`question_hash` = sha256 de l'id, `track` = nom du jeu, `seed`, `status` `truncated` ou `ok`, `score` 0/1, `success`). McNemar entre deux éditions sans nouveau code de statistique.

## Préparation (hors commande, documentée au README)

1. Données : téléchargement de MATH-500 et du test de GSM8K sous `heldout/grover/` par l'orchestrateur, **après accord d'Anaël** (la décision 3 n'autorise que le corpus de dérive).
2. GGUF bf16 par édition : `apply-diff` (original + diff, ou diff témoin) vers un checkpoint, puis `convert_hf_to_gguf.py --outtype bf16` de llama.cpp ; sha256 du GGUF consigné. Aucune exécution de modèle.
3. Essai pilote (Anaël) : 10 problèmes de MATH-500 sur l'original, pour mesurer le débit réel avant la campagne.

## Durée et coût (à valider par Anaël avant lancement)

Totaux de Grover sur MATH-500 : ~23 000 tokens par problème pour le MIT, ~16 000 pour l'empilement ; la base est tronquée à 32 768 dans plus de 90 % des cas. Estimation grossière, non mesurée : 3 à 5 M de tokens par modèle pour 100 + 100 problèmes, ~20 M pour cinq modèles (original, MIT, s1, deux témoins), soit **9 à 18 h** sur la tour RTX 3050 à 300 à 600 tokens/s cumulés. Coût en euros : électricité seulement. Le pilote remplace cette estimation.

## Critères d'acceptation

- Given un faux serveur (fil `http.server` du test) qui rend un `\boxed{42}` correct, When `math-eval`, Then `correct` vrai, `truncated` faux, et la requête envoyée porte exactement les réglages ci-dessus (température, top_p, top_k, presence_penalty, repeat_last_n, max_tokens, seed = indice, enable_thinking).
- Given le jeu MATH-500 synthétique de 500 ids, When le sous-ensemble est calculé, Then il égale `random.Random(0).sample(ids, 100)` dans l'ordre du fichier.
- Given `finish_reason == "length"` avec un `\boxed` dans le raisonnement, Then `truncated` vrai et la réponse est notée sur le texte partiel.
- Given les cas de `normalize_answer` (`\dfrac{1}{2}` contre `1/2`, `\left(3\right)` contre `(3)`, `1,000` contre `1000`, `\text{cm}`), Then la notation suit celle de Grover ; GSM8K : `\boxed` non numérique → dernier nombre.
- Given une interruption après 7 problèmes, When on relance, Then seuls les 93 restants sont demandés ; Given des réglages changés, Then refus (code 2).
- Given un fichier hors `heldout/`, ou d'un nombre de lignes inattendu, Then refus (code 2), rien d'écrit.
- Given deux fichiers `math-eval`, When `paired-test`, Then un `paired-v1` valide (test de contrat sur la vraie sortie).
- Aucun texte de problème ni sortie de modèle dans le JSON et le Markdown publiés.

## Tests

Faux serveur HTTP local (thread), données synthétiques ; aucun modèle, aucun téléchargement. Réaligner `tests/test_paired.py` (nouveau schéma accepté). Chercher dans `tests/` les textes du README modifiés.

## Hors périmètre

Lancement de `llama-server` et campagne réelle (Anaël), téléchargement des jeux, empilement Astra + Opus de Grover (reconstructible par son `scripts/apply_edits.py`, story suivante si Anaël le veut : les chiffres publiés servent de référence en attendant), MMLU-Pro, HumanEval et MBPP.
