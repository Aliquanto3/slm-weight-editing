# Run autonome — epic 3, témoins et garde-fous (avant la séance s2)

Fichier d'état de l'orchestrateur, à relire en premier après chaque `/clear`. Lu par `/agent-cost-kit:avancement-run`. Spec et contrats : `_bmad-output/specs/spec-temoins-garde-fous/SPEC.md`. Runs précédents : `archive/run-autonome-lot1.md`, `archive/run-autonome-harnais-v2.md`.

## Périmètre

| Périmètre | Epics | Note |
|---|---|---|
| Dans le run | Epics 3 à 3 | 3.1, 3.2 et 3.3 (pistes 1 à 3 de la veille), puis release v0.3.0 |
| Hors run | Epics 3 à 3 | 3.4, 3.5 et 3.6 (pistes 4 à 6) : GPU ou API, durée et coût à valider par Anaël avant lancement |

Au plus 2 stories en développement à la fois, chacune dans son worktree.

## Règles

- Chaîne par story : dev-story (Sonnet) → second-avis (Haiku) → reviewer (Opus, avec la liste du second avis) → PR → CI verte → fusion par merge commit.
- Fiche courte pour 3.3 (`story-3-3-derive.md`) ; critères de 3.1 et 3.2 dans le prompt de dev-story, d'après `SPEC.md`.
- Fiche de veille (`docs/veille-concurrence-2026-12-20.md`) commitée dans la PR de 3.1.
- Fichiers d'état du run : jamais dans une PR de story, PR `chore/etat-run-*` à part.
- Suite complète : la CI de branche (trois OS) sert de porte de fusion. Attente : `gh run watch <id> --interval 60`.
- Aucun Ollama, aucune séance d'édition, aucun calcul sur un modèle réel lancés par un agent de story : tests sur tenseurs et modèles synthétiques, CPU seulement.
- Release v0.3.0 seulement après une CI verte de `main` sur le commit tagué.
- Heure du journal prise par `date`. `uv run python`, jamais `python` nu.

## Sessions autorisées à modifier le périmètre

- (aucune)

## Contrats partagés en cours

- Formats `paired-v1`, `drift-v1` et champ `control` du diff témoin : `SPEC.md`. 3.2 lit les sorties de 3.1 et 3.3.
- `__init__.py` : chaque story ajoute une seule ligne d'enregistrement de sa commande ; conflit attendu, résolu au rebase.

## Sprint 3 — témoins et garde-fous

| Vague | Stories en parallèle | Après | Fichiers ou écrans touchés |
|---|---|---|---|
| V0 | 3.1 · 3.3 | — | 3.1 `random_control.py`, `paired.py` ; 3.3 `drift.py` ; les deux `__init__.py`, README |
| V1 | 3.2 | 3.2 ← 3.1 ; 3.2 ← 3.3 | `verdict.py`, `protocole/`, `docs/garde-fous-s2.md`, `__init__.py`, README |

## Journal

- 2026-12-20 17:19 · run · décision · plan de l'epic 3 et choix 1 à 5 validés par Anaël (SPEC.md) · —
- 2026-12-20 17:20 · 3.1 · dev · lancé (worktree slm-wt-3-1, fiche de veille commitée) · 57a5c02
- 2026-12-20 17:20 · 3.3 · dev · lancé (worktree slm-wt-3-3) · —
- 2026-12-20 17:38 · run · fusion · PR #45 (état du run, spec, contrats) MERGED · 50cfe92
- 2026-12-20 17:38 · 3.1 · dev · fini, 15 tests verts, ruff vert ; incident git stash partagé entre worktrees corrigé par l'agent ; échecs locaux de test_session_workspace.py aussi présents sur main (poste, CI verte) · a03f963
- 2026-12-20 17:38 · 3.1 · second-avis · lancé · a03f963
- 2026-12-20 17:48 · 3.1 · second-avis · 1 medium, 6 low · a03f963
- 2026-12-20 17:48 · 3.1 · review · passe 1 : medium et 5 low corrigés, 2 low écartés, aucun Important restant ; PR #46 ouverte · dcf21e3
- 2026-12-20 17:48 · 3.3 · dev · fini, 7 tests verts ; cause des échecs locaux trouvée : state.json étranger dans %TEMP% (le harnais remonte les dossiers parents) · 38cc2a1
- 2026-12-20 17:48 · 3.3 · second-avis · 2 medium (q8_0 arrondi en bf16, test cuda sans monkeypatch), 6 low ; revue lancée · 38cc2a1
- 2026-12-20 17:52 · 3.1 · fusion · PR #46 MERGED après CI verte des trois OS · 0cb4cae
- 2026-12-20 17:59 · 3.3 · review · passe 1 : 2 medium (calcul float32, test CUDA isolé) et 4 low corrigés, 2 low écartés, aucun Important restant ; rebasée sur main après 3.1, PR #47 ouverte · 4410f99
- 2026-12-20 17:59 · 3.2 · dev · lancé (worktree slm-wt-3-2, depuis main 0cb4cae) · —
- 2026-12-20 18:04 · 3.3 · fusion · PR #47 MERGED après CI verte des trois OS · 17dd286
- 2026-12-20 18:05 · 3.2 · dev · fini, 30 tests verts, ruff vert ; rebasée sur main après 3.3 (conflits additifs README et __init__.py résolus) · 5ca4156
- 2026-12-20 18:05 · 3.2 · second-avis · lancé · —
- 2026-12-20 18:17 · 3.2 · second-avis · 2 medium (catégorie d'un seul côté ignorée, pas de test sur les sorties réelles), 4 low · 5ca4156
- 2026-12-20 18:17 · 3.2 · review · passe 1 : 2 medium et 4 low corrigés, aucun Important restant ; PR #48 ouverte · 52d4e7d
- 2026-12-20 18:23 · 3.2 · fusion · PR #48 MERGED après CI verte des trois OS · 961d969
- 2026-12-20 18:23 · run · décision · state.json étranger (tests e2e de hl2-h7) supprimé de %TEMP% sur accord d'Anaël ; durcissement de _is_under_session proposé en tâche à part · —
- 2026-12-20 18:23 · run · release · version 0.3.0 préparée (PR d'état et de version) · —
- 2026-12-20 18:37 · run · release · v0.3.0 taguée et publiée après CI verte de main (run 50657040233) · 7f19d75
- 2026-12-20 18:37 · run · ménage · worktrees slm-wt-3-1, 3-2, 3-3 retirés, branches locales fusionnées supprimées ; fin du run (3.4 à 3.6 hors run, coût à valider par Anaël) · —
