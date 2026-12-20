"""Test apparié question par question entre deux fichiers de scores du banc (story 3.1).

Entrée : deux `scores/<modèle>.jsonl` de `slm-quality-bench` (une ligne par (question_hash,
track, seed), champs `status`, `score` 0-1 ou nul, `success` booléen ou nul ; lignes `qb.score/1`
de l'export du banc, ou `qb.grading/1` si elles portent ces mêmes champs). Par piste :
McNemar exact bilatéral sur `success` (unités où les deux sont non nuls), McNemar exact sur la
troncature (`status == "truncated"`, unités où les deux sont notés) et écart moyen de `score`
(B - A) avec IC 95 % par bootstrap apparié (2 000 tirages, graine 20261220).
Une seule graine par (question, piste) : plusieurs graines d'une même question ne sont pas
indépendantes, le fichier est refusé. `unmatched_a` / `unmatched_b` : unités d'un seul côté.
La sortie (`slm-weight-editing/paired-v1`) ne contient ni empreinte de question ni chemin.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

SCHEMA = "slm-weight-editing/paired-v1"
RESAMPLES = 2000
BOOTSTRAP_SEED = 20261220
DEFAULT_DIR = "models/comparaisons-appariees"
_ACCEPTED = ("qb.score/1", "qb.grading/1")
_REQUIRED = ("question_hash", "track", "seed", "status", "score", "success")


class PairedError(ValueError):
    """Entrées incompatibles ou illisibles (code 2)."""

    exit_code = 2


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """p exact bilatéral : min(1, 2 P(X <= min(b, c))), X ~ Binomiale(b + c, 1/2).

    Somme en entiers exacts (aucune perte de précision pour les grands n).
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    m = min(only_a, only_b)
    total, comb = 0, 1
    for k in range(m + 1):
        total += comb
        comb = comb * (n - k) // (k + 1)
    return min(1.0, 2 * total / (1 << n))


def read_scores(path: str | Path) -> dict[tuple[str, str, int], dict]:
    """Lignes de scores indexées par (question_hash, track, seed)."""
    name = Path(path).name
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise PairedError(f"{name} : illisible ({type(exc).__name__})") from exc
    out: dict[tuple[str, str, int], dict] = {}
    seen: set[tuple[str, str]] = set()
    for number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError as exc:
            raise PairedError(f"{name} ligne {number} : JSON invalide") from exc
        if not isinstance(row, dict) or row.get("schema", _ACCEPTED[0]) not in _ACCEPTED:
            raise PairedError(f"{name} ligne {number} : schéma {' ou '.join(_ACCEPTED)} attendu")
        if any(k not in row for k in _REQUIRED):
            raise PairedError(
                f"{name} ligne {number} : champs {', '.join(_REQUIRED)} requis "
                "(export scores/<modèle>.jsonl du banc)"
            )
        score, success, seed = row["score"], row["success"], row["seed"]
        if type(seed) is not int or seed < 0:
            raise PairedError(f"{name} ligne {number} : seed entier positif ou nul attendu")
        if score is not None and (
            isinstance(score, bool) or not (isinstance(score, int | float) and 0 <= score <= 1)
        ):
            raise PairedError(f"{name} ligne {number} : score hors de 0-1")
        if success is not None and not isinstance(success, bool):
            raise PairedError(f"{name} ligne {number} : success ni booléen ni nul")
        key = (str(row["question_hash"]), str(row["track"]), seed)
        if key in out:
            raise PairedError(f"{name} ligne {number} : unité en double")
        if key[:2] in seen:
            # Plusieurs graines d'une même question ne sont pas indépendantes : McNemar et le
            # bootstrap les traiteraient comme des unités distinctes (p trop optimiste).
            raise PairedError(
                f"{name} ligne {number} : plusieurs graines pour une même question et piste ; "
                "test apparié limité à une graine par question"
            )
        seen.add(key[:2])
        out[key] = row
    if not out:
        raise PairedError(f"{name} : aucune ligne de score")
    return out


def read_set_hash(path: str | Path) -> str:
    """`set.hash` d'un summary.json du banc (qb.report/1 ou /2)."""
    name = Path(path).name
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PairedError(f"{name} : summary.json illisible ({type(exc).__name__})") from exc
    schema = data.get("schema") if isinstance(data, dict) else None
    if schema not in ("qb.report/1", "qb.report/2"):
        raise PairedError(f"{name} : schéma qb.report/1 ou qb.report/2 attendu")
    found = data.get("set")
    value = found.get("hash") if isinstance(found, dict) else None
    if not isinstance(value, str) or not value:
        raise PairedError(f"{name} : set.hash absent")
    return value


def _contingency(pairs: list[tuple[bool, bool]]) -> dict:
    a = sum(1 for x, _ in pairs if x)
    b = sum(1 for _, y in pairs if y)
    both = sum(1 for x, y in pairs if x and y)
    only_a, only_b = a - both, b - both
    n = len(pairs)
    return {
        "n": n,
        "both": both,
        "only_a": only_a,
        "only_b": only_b,
        "neither": n - both - only_a - only_b,
        "rate_a": a / n if n else None,
        "rate_b": b / n if n else None,
        "p_exact": mcnemar_exact(only_a, only_b),
    }


def _score_block(pairs: list[tuple[float, float]]) -> dict:
    n = len(pairs)
    if n == 0:
        return dict.fromkeys(("mean_a", "mean_b", "diff", "ci_low", "ci_high"), None) | {"n": 0}
    arr = np.array(pairs, dtype=np.float64)
    d = arr[:, 1] - arr[:, 0]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.array([d[rng.integers(0, n, n)].mean() for _ in range(RESAMPLES)])
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "mean_a": float(arr[:, 0].mean()),
        "mean_b": float(arr[:, 1].mean()),
        "diff": float(d.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def paired_tracks(a: dict, b: dict) -> list[dict]:
    tracks = sorted({k[1] for k in a} | {k[1] for k in b})
    out = []
    for track in tracks:
        in_a = {k for k in a if k[1] == track}
        in_b = {k for k in b if k[1] == track}
        keys = sorted(in_a & in_b)
        ra, rb = [a[k] for k in keys], [b[k] for k in keys]
        succ = [
            (x["success"], y["success"])
            for x, y in zip(ra, rb, strict=True)
            if x["success"] is not None and y["success"] is not None
        ]
        trunc = [
            (x["status"] == "truncated", y["status"] == "truncated")
            for x, y in zip(ra, rb, strict=True)
            if x.get("score") is not None and y.get("score") is not None
        ]
        score = [
            (float(x["score"]), float(y["score"]))
            for x, y in zip(ra, rb, strict=True)
            if x.get("score") is not None and y.get("score") is not None
        ]
        out.append(
            {
                "track": track,
                "n_units": len(keys),
                "unmatched_a": len(in_a - in_b),
                "unmatched_b": len(in_b - in_a),
                "success": _contingency(succ),
                "truncation": _contingency(trunc),
                "score": _score_block(score),
            }
        )
    return out


def paired_test(
    scores_a: str | Path,
    scores_b: str | Path,
    *,
    label_a: str = "A",
    label_b: str = "B",
    summary_a: str | Path | None = None,
    summary_b: str | Path | None = None,
) -> dict:
    hashes = [read_set_hash(p) for p in (summary_a, summary_b) if p is not None]
    if len(set(hashes)) > 1:
        raise PairedError("les deux summary.json n'ont pas le même set.hash : appariement refusé")
    return {
        "schema": SCHEMA,
        "label_a": label_a,
        "label_b": label_b,
        "set_hash": hashes[0] if hashes else None,
        "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED},
        "tracks": paired_tracks(read_scores(scores_a), read_scores(scores_b)),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def render_markdown(result: dict) -> str:
    la, lb = result["label_a"], result["label_b"]
    lines = [
        f"# Test apparié : {la} contre {lb}",
        "",
        f"Écart = {lb} - {la}. McNemar exact bilatéral ; IC 95 % de l'écart de score par "
        f"bootstrap apparié ({result['bootstrap']['resamples']} tirages, graine "
        f"{result['bootstrap']['seed']}). set.hash : {result['set_hash'] or 'non vérifié'}.",
        "",
    ]
    for t in result["tracks"]:
        lines += [
            f"## Piste {t['track']} ({t['n_units']} unités communes ; hors appariement : "
            f"{t['unmatched_a']} chez {la} seul, {t['unmatched_b']} chez {lb} seul)",
            "",
        ]
        lines += [
            f"| Mesure | n | les deux | {la} seul | {lb} seul | aucun "
            f"| taux {la} | taux {lb} | p |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for label, key in (("Succès", "success"), ("Troncature", "truncation")):
            c = t[key]
            lines.append(
                f"| {label} | {c['n']} | {c['both']} | {c['only_a']} | {c['only_b']} | "
                f"{c['neither']} | {_pct(c['rate_a'])} | {_pct(c['rate_b'])} | "
                f"{c['p_exact']:.4g} |"
            )
        s = t["score"]
        if s["n"]:
            lines += [
                "",
                f"Score (n = {s['n']}) : {la} {s['mean_a']:.4f}, {lb} {s['mean_b']:.4f}, "
                f"écart {s['diff']:+.4f} [{s['ci_low']:+.4f} ; {s['ci_high']:+.4f}].",
            ]
        else:
            lines += ["", "Score : aucune unité notée des deux côtés."]
        lines.append("")
    return "\n".join(lines)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "x"


def write_result(result: dict, out: str | Path) -> tuple[Path, Path]:
    js = Path(out)
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = js.with_suffix(".md")
    md.write_text(render_markdown(result), encoding="utf-8")
    return js, md


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "paired-test",
        help="test de McNemar apparié et écart de score entre deux fichiers de scores du banc",
        description="Appariement question par question (question_hash, piste, graine) par piste.",
    )
    p.add_argument("--scores-a", required=True, help="scores/<modèle>.jsonl du banc (A)")
    p.add_argument("--scores-b", required=True, help="scores/<modèle>.jsonl du banc (B)")
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--summary-a", help="summary.json de A (set.hash vérifié)")
    p.add_argument("--summary-b", help="summary.json de B (set.hash vérifié)")
    p.add_argument("--out", help=f"JSON de sortie (défaut {DEFAULT_DIR}/<a>-vs-<b>.json)")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    try:
        result = paired_test(
            args.scores_a,
            args.scores_b,
            label_a=args.label_a,
            label_b=args.label_b,
            summary_a=args.summary_a,
            summary_b=args.summary_b,
        )
        out = args.out or f"{DEFAULT_DIR}/{_slug(args.label_a)}-vs-{_slug(args.label_b)}.json"
        js, md = write_result(result, out)
    except (PairedError, OSError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return getattr(exc, "exit_code", 1)
    for t in result["tracks"]:
        c = t["success"]
        print(
            f"{t['track']} : {t['n_units']} unités, succès {args.label_a} seul {c['only_a']}, "
            f"{args.label_b} seul {c['only_b']}, p = {c['p_exact']:.4g}"
        )
    print(f"Rapport : {md}")
    print(f"Chiffres : {js}")
    return 0
