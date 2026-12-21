<!-- Veille concurrentielle du 2026-12-20, faite depuis la recherche par topic GitHub et le web. Synthèse des dix projets : https://claude.ai/artifact/V3WtjaFGqRpjUdtVXCkREA -->

# slm-weight-editing

**Objectif initial** : reproduire avec Claude l'expérience du MIT (un LLM corrige un défaut d'un petit modèle en éditant quelques poids, sans gradient), puis l'étendre à d'autres petits modèles et d'autres défauts, avec une mesure indépendante en français (slm-quality-bench), un report dans le GGUF Ollama officiel et un protocole vérifiable (budget de lots compté, jeux réservés hors de portée, diff sha256).
**Topics étudiés** : weight-editing, interpretability, slm. Le topic weight-editing ne compte que des dépôts récents et peu étoilés (moins de 25 ★) ; interpretability et slm ne remontent rien de proche. Recherche complétée par le web et la liste [awesome-weight-space-programming](https://github.com/SajjadPSavoji/awesome-weight-space-programming) (14 ★, tenue à jour le 2026-12-19), dont les références citées ici ont été vérifiées à la source.

## Concurrents principaux

| Concurrent (lien) | Type / maturité | Features | Fond technique | Interface |
|---|---|---|---|---|
| [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (MIT CSAIL) | Billet de référence, 2026-11-02 ; [modèle publié](https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming) | Lire, réparer et écrire des poids ; l'édition anti-boucle de Qwen3.5-0.8B est le point de départ du projet | GPT-6 Astra, session Python, 50 lots ; retrait d'une direction (0,016 % des poids) ; MATH-500 de 7,9 % à 48,1 % ; ses éditions enlèvent un blocage, sans ajouter une compétence absente | Billet, poids publiés |
| [Independently Discovered Weight Edits Compose](https://ajaygrover.github.io/weight-space-programming-stacking/) (A. Grover, [code](https://github.com/ajaygrover/weight-space-programming-stacking)) | Réplication indépendante, préprint, nov. 2026 | Réplique l'édition du MIT, fait chercher une seconde édition par **Claude Opus 5.5**, puis empile les deux | Direction de Claude presque orthogonale à celle d'Astra (cos ≈ 0,1) ; empilement 52,2 % sur MATH-500 avec 31 % de tokens en moins ; **deux éditions aléatoires de même taille en témoin** (20/100) ; McNemar | Script qui reconstruit les éditions bit à bit, sorties par problème, graphiques ; un GPU de 16 Go |
| [WSP-Scope](https://arxiv.org/abs/2611.09382) ([code](https://github.com/WSP-Scope/WSP-Scope-Project)) | Préprint, 2026-11-06 | 16 trajectoires d'édition sur 7 bancs, Qwen3.5-0.8B et 9B | Jusqu'à +29,45 points sur MATH-500 avec 1 023 paramètres modifiés ; transfert partiel vers GPQA, IFEval, SciBench ; 6 trajectoires sur 16 gardent les poids d'origine faute de validation fiable | Page projet, code |
| [WeightBench](https://arxiv.org/abs/2611.18553) et [OpenWSP](https://arxiv.org/abs/2611.36676) | Bancs, préprints de nov. 2026 ; [WeightBench](https://github.com/Aayush-Marasini/WeightBench) 9 ★ | WeightBench : 42 tâches en 5 pistes (lire, réparer, écrire, reconnaître une édition impossible, compresser). OpenWSP : 152 tâches publiques sur des SLM de 360 M à 1,7 Md | WeightBench : Opus 5.5 premier des modèles Claude (0,535) ; les agents « ne savent pas encore réparer un modèle de langage ». OpenWSP : indice d'amélioration 0–100, part de l'écart comblé, jeux réservés cachés ; meilleur agent 51,0 | Bac à sable, classement en ligne |
| [weight-space-sycophancy-repair](https://github.com/yurijmikhalevich/weight-space-sycophancy-repair) | Étude, 2 ★, nov. 2026 | Opus 5.5 et Fable 5.2 retirent une complaisance entraînée dans Gemma 3 270M | Jumeau honnête comme cible ; éditions aléatoires de même taille ; dérive mesurée par KL sur WikiText et du chat ; **garde-fous fixés d'avance** qui classent chaque séance (Fixed, Collateral, Broken). Aucune séance ne tient tous les garde-fous | Transcriptions, réponses brutes, tenseurs édités et audits publiés (CC BY) ; modèles sur Hugging Face |
| [Oumi Weights Lab](https://github.com/oumi-ai/weights-lab) | Skill d'agent, 16 ★, v0.5 expérimentale, actif (2026-12-14) | Plugin Claude Code et Codex : charger le modèle une fois, éditer de façon réversible (`undo`), évaluer, exporter | Reproduit l'édition publiée (MATH-500 51,25 % contre 7,85 %) ; boucle sans surveillance avec jeux dev et réservé et porte de validation ; quantification 4 et 8 bits au chargement | Skill, CLI, API Python ; pas d'interface graphique |
| [Vespasian](https://github.com/chrisvoncsefalvay/vespasian) | Outil, 4 ★, nov. 2026 | Un LLM propose des modifications de tenseurs, l'outil les note et ne garde que celles qui améliorent la validation | Escalade à budget en dollars ; contrôles de santé (copie, arithmétique, JSON, MMLU) ; jeu de test réservé ; Qwen3.5-0.8B, Gemma 3 1B ; refuse les modèles quantifiés | Application de terminal (Rust), atelier sur Hugging Face Spaces, export des trajectoires |
| [Heretic](https://codeberg.org/p-e-w/heretic) | Outil très diffusé (48,5 k ★) ; **dépôt GitHub archivé** le 2026-11-28, suite sur Codeberg | Retire automatiquement une direction (ici, le refus) sans post-entraînement | Ablation directionnelle optimisée par Optuna, qui minimise à la fois le nombre de refus et la divergence KL avec l'original | Une commande, évaluation intégrée |

## Ce qui distingue déjà le projet

- **Report dans le GGUF Ollama officiel avec contrôle de fidélité de la requantification** : les autres évaluent en précision pleine (Vespasian et la plupart refusent le quantifié). C'est le seul à mesurer ce qui arrive vraiment sur le poste de l'utilisateur.
- **Banc indépendant en français, régressions comprises** (slm-quality-bench), là où les autres mesurent surtout MATH-500 ou GSM8K.
- **Protocole anti-triche outillé** : budget de lots compté par le harnais, jeux réservés inaccessibles, audit de la transcription, diff publié avec sha256 et rejeu. Seuls sycophancy-repair et Grover publient autant de traces.
- **Mesure du taux de réponses tronquées avec et sans raisonnement**, utile car Grover montre qu'une partie des gains vient du simple fait de finir la réponse.

**Redondance** : le lot 1 (Claude sur Qwen3.5-0.8B contre les boucles) est déjà couvert par Grover (Opus 5.5 trouve une autre édition, et l'empilement bat le MIT), par WSP-Scope et par la reproduction d'Oumi. La valeur du projet doit donc venir du banc français, du GGUF quantifié et du lot 2 (autres modèles et défauts). WeightBench et OpenWSP fournissent des bancs publics où se situer.

## Pistes d'inspiration

Classées par rapport gain / effort.

1. **Témoin « édition aléatoire de même taille » et test de McNemar apparié** — source : Grover, sycophancy-repair (déjà noté « à reprendre » dans `docs/CADRAGE.md`). Une commande qui génère une édition aléatoire de même forme et de même norme que le diff gelé, passée au même banc. Gain : crédibilité scientifique ; sans ce témoin, un gain peut venir de n'importe quelle perturbation. Effort **S**.
2. **Garde-fous fixés avant la séance et verdict en étiquettes** (corrigé, dégâts collatéraux, cassé) — source : sycophancy-repair. Les seuils de régression du banc français et de dérive sont écrits avant s2, et le rapport classe chaque édition. Gain : lisibilité des résultats, honnêteté du protocole. Effort **S**.
3. **Mesure de dérive hors banc** : divergence KL ou perplexité sur un texte neutre français, avant et après édition, et après requantification — sources : sycophancy-repair, Heretic, embedding.in. Gain : détecte l'oubli que le banc ne voit pas ; chiffre comparable aux autres études. Effort **S/M**.
4. **Un point de comparaison commun** : rapporter aussi MATH-500 (ou GSM8K réservé) avec le plafond de tokens de Grover, et rejouer s1 / s2 sur l'édition MIT et l'empilement Astra + Opus — source : Grover, WSP-Scope. Gain : comparabilité directe avec 46,8–52,2 % publiés. Effort **M** (GPU). Précision du 2026-12-21 : 46,8 % (édition MIT) et 52,2 % (empilement) valent sur les 500 problèmes ; le témoin aléatoire (20 % contre 6 % pour la base) et Opus seul (40 %) ne sont publiés que sur un sous-ensemble de 100 problèmes tiré par `random.Random(0)`, pas sur les 100 premiers. Fiche : `story-3-4-math-grover.md`.
5. **Ligne de base automatique sans LLM** : une recherche d'ablation à budget égal, façon Heretic (optimiser défaut corrigé + KL), sur la même direction — source : Heretic, Vespasian. Elle répond à la question que pose tout lecteur : le raisonnement de Claude bat-il une recherche mécanique bon marché ? Effort **M**.
6. **Se situer sur un banc public pour le lot 2** : passer quelques tâches « réparer » d'OpenWSP (SLM de 360 M à 1,7 Md, comme Granite 350M) avec le harnais — source : OpenWSP, WeightBench. Précision du 2026-12-21 : OpenWSP n'a pas de tâche « réparer » et son harnais n'est pas publié ; les tâches FIX « LOOP » de WeightBench (Qwen3.5-0.8B, boucles) prennent le relais, fiche `story-3-6-banc-public.md`. Gain : comparabilité entre agents éditeurs, visibilité. Effort **M/L**.

## Sources

- MIT CSAIL, Sparks of WSP : <https://rikiyat.github.io/blog/weight-space-programming/>
- Grover, réplication et empilement : <https://ajaygrover.github.io/weight-space-programming-stacking/>
- WSP-Scope : <https://arxiv.org/abs/2611.09382>, <https://wsp-scope.github.io/>
- WeightBench : <https://arxiv.org/abs/2611.18553>, <https://github.com/Aayush-Marasini/WeightBench>
- OpenWSP : <https://arxiv.org/abs/2611.36676>, <https://moreirap12.github.io/OpenWSP/>
- weight-space-sycophancy-repair : <https://github.com/yurijmikhalevich/weight-space-sycophancy-repair>
- Oumi Weights Lab : <https://github.com/oumi-ai/weights-lab>
- Vespasian : <https://github.com/chrisvoncsefalvay/vespasian>
- Heretic : <https://github.com/p-e-w/heretic> (archivé), <https://codeberg.org/p-e-w/heretic>
- weight-space-bench (classement MinAtar et édition maths en option) : <https://github.com/eomcaleb/weight-space-bench>
- AlphaEdit (édition en forme close sous contrainte d'espace nul, ICLR 2025) : <https://arxiv.org/abs/2410.02355> ; EasyEdit : <https://github.com/zjunlp/EasyEdit> (2,9 k ★, actif)
- Liste awesome-weight-space-programming : <https://github.com/SajjadPSavoji/awesome-weight-space-programming>
- Recherches GitHub par topic du 2026-12-20 (`gh search repos --topic …`).
