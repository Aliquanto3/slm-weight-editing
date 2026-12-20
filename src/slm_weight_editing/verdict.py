"""Verdict d'une édition contre les garde-fous fixés avant la séance (story 3.2).

Entrées : garde-fous (`slm-weight-editing/guardrails-v1`), JSON de `compare-edits` (A = original,
B = édité), `summary.json` du banc facultatif (significativité par catégorie : `reject` de Holm
contre le meneur), témoins `paired-v1` (A = témoin, B = édité), dérive `drift-v1` facultative.
Sortie `slm-weight-editing/verdict-v1` : étiquette, critères, usage pratique, sha256 des
garde-fous. Aucun seuil dans le code : tout vient du JSON de garde-fous.
Ni empreinte de question, ni chemin absolu dans la sortie.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA = "slm-weight-editing/verdict-v1"
GUARDRAILS_SCHEMA = "slm-weight-editing/guardrails-v1"
PAIRED_SCHEMA = "slm-weight-editing/paired-v1"
DRIFT_SCHEMA = "slm-weight-editing/drift-v1"
DEFAULT_GUARDRAILS = "protocole/garde-fous-s2.json"
DEFAULT_DIR = "models/verdicts"
LABELS = ("corrigee", "degats_collateraux", "cassee", "inoperante")
_EPS = 1e-12


class VerdictError(ValueError):
    """Entrée invalide (code 2)."""


def _load(path: str | Path, what: str) -> dict:
    name = Path(path).name
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VerdictError(f"{what} {name} : illisible ({type(exc).__name__})") from exc
    if not isinstance(data, dict):
        raise VerdictError(f"{what} {name} : objet JSON attendu")
    return data


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _req(d: dict, *keys: str):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            raise VerdictError(f"garde-fous : champ {'.'.join(keys)} manquant")
        cur = cur[k]
    return cur


def load_guardrails(path: str | Path) -> tuple[dict, str]:
    g = _load(path, "garde-fous")
    if g.get("schema") != GUARDRAILS_SCHEMA:
        raise VerdictError(f"garde-fous : schéma {GUARDRAILS_SCHEMA} attendu")
    for keys in (
        ("tracks", "reasoning"),
        ("tracks", "no_reasoning"),
        ("variant",),
        ("defect", "truncation_drop_min"),
        ("defect", "truncation_change_ci_high_max"),
        ("control", "alpha"),
        ("damage", "kl_mean_max"),
        ("damage", "ppl_ratio_max"),
        ("broken", "score_drop_min"),
        ("broken", "kl_mean_max"),
        ("broken", "ppl_ratio_max"),
    ):
        _req(g, *keys)
    for keys in keys_numeric():
        if _num(_req(g, *keys)) is None:
            raise VerdictError(f"garde-fous : {'.'.join(keys)} doit être un nombre")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return g, digest


def keys_numeric() -> list[tuple[str, ...]]:
    return [
        ("defect", "truncation_drop_min"),
        ("defect", "truncation_change_ci_high_max"),
        ("control", "alpha"),
        ("damage", "kl_mean_max"),
        ("damage", "ppl_ratio_max"),
        ("broken", "score_drop_min"),
        ("broken", "kl_mean_max"),
        ("broken", "ppl_ratio_max"),
    ]


# --- Lecture des mesures ------------------------------------------------------------------------


def _bench_rows(compare: dict) -> tuple[dict[tuple[str, str], dict], set[tuple[str, str]]]:
    """Lignes mesurées des deux côtés, et clés présentes d'un seul côté (`missing` non nul)."""
    bench = compare.get("bench")
    if not isinstance(bench, list):
        raise VerdictError("compare-edits : section bench absente (fournir des summary.json)")
    rows, absent = {}, set()
    for r in bench:
        if not isinstance(r, dict) or "track" not in r or "category" not in r:
            raise VerdictError("compare-edits : ligne bench invalide")
        key = (str(r["track"]), str(r["category"]))
        if r.get("missing") is None:
            rows[key] = r
        else:
            absent.add(key)
    return rows, absent


def _summary_evidence(path: str | Path, edit_tag: str, original_tag: str) -> dict:
    """(piste, catégorie) -> (variation édité - original, reject) d'après le meneur du banc."""
    data = _load(path, "summary")
    if data.get("schema") != "qb.report/1":
        raise VerdictError("summary.json : schéma qb.report/1 attendu")
    seen: set[str] = set()
    out: dict[tuple[str, str], tuple[float, bool]] = {}
    for track in data.get("tracks", []):
        for scope in track.get("scopes", []):
            for e in scope.get("models", []):
                if isinstance(e.get("model"), str):
                    seen.add(e["model"])
            leader = scope.get("leader")
            usage = scope.get("usage")
            key = (str(track.get("track")), "global" if usage is None else str(usage))
            for c in scope.get("comparisons", []):
                diff = _num(c.get("diff"))
                if diff is None or not isinstance(c.get("reject"), bool):
                    continue
                # diff = meneur - autre modèle ; on veut édité - original.
                if leader == edit_tag and c.get("model") == original_tag:
                    out[key] = (diff, c["reject"])
                elif leader == original_tag and c.get("model") == edit_tag:
                    out[key] = (-diff, c["reject"])
    for tag in (edit_tag, original_tag):
        if tag not in seen:
            raise VerdictError(f"summary.json : modèle {tag!r} absent (présents : {sorted(seen)})")
    return out


class _Bench:
    """Variations (édité - original) et significativité, banc de préférence, Newcombe sinon."""

    def __init__(self, rows: dict, evidence: dict | None):
        self.rows = rows
        self.evidence = evidence or {}

    def score_change(self, track: str, cat: str) -> tuple[float, bool, str] | None:
        """(variation, déclin significatif, source) ; None si la mesure manque."""
        row = self.rows.get((track, cat))
        if row is None or not isinstance(row.get("score"), dict):
            return None
        s = row["score"]
        a, b = _num(s.get("a")), _num(s.get("b"))
        lo = _num(s.get("ci_low"))
        if a is None or b is None or lo is None:
            return None
        if (track, cat) in self.evidence:
            change, reject = self.evidence[(track, cat)]
            return change, bool(reject and change < 0), "bench_holm"
        # Newcombe : diff = A - B, donc variation = -diff, borne haute = -ci_low.
        change = b - a
        return change, -lo < 0, "newcombe"


def _crit(name, role, value, threshold, result, source, detail=None) -> dict:
    c = {
        "name": name,
        "role": role,
        "value": value,
        "threshold": threshold,
        "result": result,
        "source": source,
    }
    if detail is not None:
        c["detail"] = detail
    return c


def _drift_variant(drift: dict | None, variant: str) -> dict | None:
    if drift is None:
        return None
    for v in drift.get("variants", []):
        if isinstance(v, dict) and v.get("name") == variant:
            return v
    return None


def evaluate(
    guard: dict,
    guard_sha: str,
    guard_name: str,
    compare: dict,
    controls: list[dict],
    drift: dict | None,
    evidence: dict | None,
    label: str,
) -> dict:
    t_on, t_off = guard["tracks"]["reasoning"], guard["tracks"]["no_reasoning"]
    rows, absent = _bench_rows(compare)
    bench = _Bench(rows, evidence)
    crit: list[dict] = []

    # Défaut : taux tronqué avec raisonnement.
    d = guard["defect"]
    tr = (rows.get((t_on, "global")) or {}).get("truncation")
    if not isinstance(tr, dict) or _num(tr.get("diff")) is None or _num(tr.get("ci_low")) is None:
        crit.append(
            _crit("defaut_tronque", "defect", None, d["truncation_drop_min"], "missing", "newcombe")
        )
    else:
        drop = float(tr["diff"])  # A - B : baisse positive
        ci_high = -float(tr["ci_low"])  # borne haute de la variation B - A
        ok = (
            drop >= d["truncation_drop_min"] - _EPS and ci_high < d["truncation_change_ci_high_max"]
        )
        crit.append(
            _crit(
                "defaut_tronque",
                "defect",
                drop,
                d["truncation_drop_min"],
                "pass" if ok else "fail",
                "newcombe",
                {"ci_high_change": ci_high, "ci_high_max": d["truncation_change_ci_high_max"]},
            )
        )

    # Témoins.
    alpha = guard["control"]["alpha"]
    for c in controls:
        name = f"temoin:{c['label_a']}"
        track = next((t for t in c["tracks"] if t.get("track") == t_on), None)
        succ = (track or {}).get("success")
        if (
            not isinstance(succ, dict)
            or _num(succ.get("p_exact")) is None
            or _num(succ.get("only_a")) is None
            or _num(succ.get("only_b")) is None
            or succ.get("n") == 0  # aucune paire : pas de mesure
        ):
            crit.append(_crit(name, "control", None, alpha, "missing", "paired"))
            continue
        beaten = succ["p_exact"] < alpha and succ["only_b"] > succ["only_a"]
        crit.append(
            _crit(
                name,
                "control",
                succ["p_exact"],
                alpha,
                "pass" if beaten else "fail",
                "paired",
                {"only_control": succ.get("only_a"), "only_edit": succ.get("only_b")},
            )
        )

    # Dégâts : score sans raisonnement.
    sc = bench.score_change(t_off, "global")
    if sc is None:
        crit.append(
            _crit("degat_score_sans_raisonnement", "damage", None, 0.0, "missing", "bench_holm")
        )
    else:
        crit.append(
            _crit(
                "degat_score_sans_raisonnement",
                "damage",
                sc[0],
                0.0,
                "fail" if sc[1] else "pass",
                sc[2],
            )
        )

    # Dégâts : catégories en recul significatif, sur l'une ou l'autre piste.
    cats = sorted({k for k in (*rows, *absent) if k[1] != "global"})
    bad, sources, unmeasured = [], set(), []
    for key in cats:
        r = bench.score_change(*key)
        if r is None:  # catégorie d'un seul côté ou sans intervalle : mesure absente
            unmeasured.append(key)
            continue
        sources.add(r[2])
        if r[1]:
            bad.append(f"{key[0]}/{key[1]}")
    if not cats:
        crit.append(_crit("degat_categories", "damage", None, 0, "missing", "bench_holm"))
    else:
        src = "newcombe" if "newcombe" in sources or not sources else "bench_holm"
        crit.append(
            _crit(
                "degat_categories",
                "damage",
                len(bad),
                0,
                "fail" if bad else "pass",
                src,
                {"categories_en_recul": bad},
            )
        )
    for key in unmeasured:
        crit.append(
            _crit(f"categorie:{key[0]}/{key[1]}", "damage", None, 0, "missing", "bench_holm")
        )

    # Cassée : score global en baisse de plus de score_drop_min et significative.
    b = guard["broken"]
    for track in (t_on, t_off):
        sc = bench.score_change(track, "global")
        name = f"cassee_score:{track}"
        if sc is None:
            crit.append(_crit(name, "broken", None, b["score_drop_min"], "missing", "bench_holm"))
        else:
            drop = -sc[0]
            bad_ = drop > b["score_drop_min"] and sc[1]
            crit.append(
                _crit(name, "broken", drop, b["score_drop_min"], "fail" if bad_ else "pass", sc[2])
            )

    # Dérive.
    var = _drift_variant(drift, guard["variant"])
    for name, role, field, limit in (
        ("degat_kl", "damage", "kl_mean", guard["damage"]["kl_mean_max"]),
        ("degat_ppl", "damage", "ppl_ratio", guard["damage"]["ppl_ratio_max"]),
        ("cassee_kl", "broken", "kl_mean", b["kl_mean_max"]),
        ("cassee_ppl", "broken", "ppl_ratio", b["ppl_ratio_max"]),
    ):
        val = _num(var.get(field)) if var else None
        if val is None:
            crit.append(_crit(name, role, None, limit, "missing", "drift"))
        else:
            crit.append(_crit(name, role, val, limit, "fail" if val > limit else "pass", "drift"))

    missing = [c["name"] for c in crit if c["result"] == "missing"]
    if not controls:
        missing.insert(0, "temoin")
    broken = any(c["role"] == "broken" and c["result"] == "fail" for c in crit)
    damaged = any(c["role"] == "damage" and c["result"] == "fail" for c in crit)
    defect_ok = any(c["role"] == "defect" and c["result"] == "pass" for c in crit)
    controls_ok = bool(controls) and all(
        c["result"] == "pass" for c in crit if c["role"] == "control"
    )
    complete = not missing
    if broken:
        verdict = "cassee"
    elif damaged:
        verdict = "degats_collateraux"
    elif defect_ok and controls_ok and complete:
        verdict = "corrigee"
    else:
        verdict = "inoperante"

    return {
        "schema": SCHEMA,
        "name": label,
        "label": verdict,
        "complete": complete,
        "missing": missing,
        "criteria": crit,
        "practical_use": _practical_use(rows, t_on, t_off),
        "guardrails": {
            "file": guard_name,
            "sha256": guard_sha,
            "session": guard.get("session"),
            "fixed_at": guard.get("fixed_at"),
        },
        "category_source": _category_source(crit, evidence),
    }


def _category_source(crit: list[dict], evidence: dict | None) -> str:
    newcombe = "newcombe (plus conservateur : modèles indépendants)"
    if evidence is None:  # pas de --summary
        return newcombe
    if any(c["source"] == "newcombe" and c["role"] != "defect" for c in crit):
        # Meneur du banc ni l'original ni l'édité sur au moins une ligne : repli sur Newcombe.
        return "mixte : bench_holm, " + newcombe + " là où le meneur est un autre modèle"
    return "bench_holm"


def _practical_use(rows: dict, t_on: str, t_off: str) -> dict:
    on = (rows.get((t_on, "global")) or {}).get("score")
    off = (rows.get((t_off, "global")) or {}).get("score")
    edit_on = _num(on.get("b")) if isinstance(on, dict) else None
    orig_off = _num(off.get("a")) if isinstance(off, dict) else None
    holds = None if edit_on is None or orig_off is None else edit_on > orig_off
    return {
        "edit_with_reasoning": edit_on,
        "original_without_reasoning": orig_off,
        "holds": holds,
    }


# --- Rapport ------------------------------------------------------------------------------------

_LABEL_FR = {
    "corrigee": "corrigée",
    "degats_collateraux": "dégâts collatéraux",
    "cassee": "cassée",
    "inoperante": "inopérante",
}
_RESULT_FR = {"pass": "ok", "fail": "échec", "missing": "absent"}


def _fmt(x) -> str:
    return "n/d" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))


def render_markdown(r: dict) -> str:
    lines = [
        f"# Verdict : {r['name']}",
        "",
        f"**Étiquette : {_LABEL_FR[r['label']]}**" + ("" if r["complete"] else " (incomplet)"),
        "",
    ]
    if r["missing"]:
        lines += [f"Mesures absentes : {', '.join(r['missing'])}.", ""]
    lines += ["| Critère | Valeur | Seuil | Résultat | Source |", "|---|---|---|---|---|"]
    for c in r["criteria"]:
        lines.append(
            f"| {c['name']} | {_fmt(c['value'])} | {_fmt(c['threshold'])} | "
            f"{_RESULT_FR[c['result']]} | {c['source']} |"
        )
    p = r["practical_use"]
    lines += [
        "",
        "## Usage pratique (à part)",
        "",
        f"Score avec raisonnement de l'édité : {_fmt(p['edit_with_reasoning'])} ; score sans "
        f"raisonnement de l'original : {_fmt(p['original_without_reasoning'])} ; "
        f"critère : {'rempli' if p['holds'] else 'non rempli' if p['holds'] is False else 'n/d'}.",
        "",
        f"Significativité par catégorie : {r['category_source']}.",
        f"Garde-fous : {r['guardrails']['file']} (sha256 {r['guardrails']['sha256']}).",
    ]
    return "\n".join(lines) + "\n"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "x"


def build(args: argparse.Namespace) -> dict:
    guard, sha = load_guardrails(args.guardrails)
    compare = _load(args.compare, "compare-edits")
    evidence = None
    if args.summary:
        if not (args.edit_tag and args.original_tag):
            raise VerdictError("--summary demande --edit-tag et --original-tag")
        evidence = _summary_evidence(args.summary, args.edit_tag, args.original_tag)
    controls = []
    for path in args.control or []:
        c = _load(path, "témoin")
        if c.get("schema") != PAIRED_SCHEMA:
            raise VerdictError(f"témoin {Path(path).name} : schéma {PAIRED_SCHEMA} attendu")
        if (
            not isinstance(c.get("tracks"), list)
            or not all(isinstance(t, dict) for t in c["tracks"])
            or not isinstance(c.get("label_a"), str)
        ):
            raise VerdictError(f"témoin {Path(path).name} : champs tracks/label_a invalides")
        controls.append(c)
    drift = None
    if args.drift:
        drift = _load(args.drift, "dérive")
        if drift.get("schema") != DRIFT_SCHEMA:
            raise VerdictError(f"dérive : schéma {DRIFT_SCHEMA} attendu")
    return evaluate(
        guard, sha, Path(args.guardrails).name, compare, controls, drift, evidence, args.label
    )


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "verdict",
        help="classe une édition (corrigée, dégâts collatéraux, cassée, inopérante)",
        description="Applique les garde-fous fixés avant la séance aux mesures d'une édition.",
    )
    p.add_argument("--guardrails", default=DEFAULT_GUARDRAILS, help="JSON guardrails-v1")
    p.add_argument("--compare", required=True, help="JSON de compare-edits (A original, B édité)")
    p.add_argument("--summary", help="summary.json du banc (original et édité dans la campagne)")
    p.add_argument("--edit-tag", help="tag de l'édité dans le summary.json")
    p.add_argument("--original-tag", help="tag de l'original dans le summary.json")
    p.add_argument("--control", action="append", help="JSON paired-v1 (A témoin, B édité)")
    p.add_argument("--drift", help="JSON drift-v1")
    p.add_argument("--label", default="edition", help="nom de l'édition dans le verdict")
    p.add_argument("--out", help=f"JSON de sortie (défaut {DEFAULT_DIR}/<label>.json)")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    try:
        result = build(args)
        out = Path(args.out or f"{DEFAULT_DIR}/{_slug(args.label)}.json")
        md = render_markdown(result)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        out.with_suffix(".md").write_text(md, encoding="utf-8")
    except VerdictError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        where = Path(exc.filename).name if exc.filename else ""
        print(f"Erreur d'écriture {where} ({type(exc).__name__})", file=sys.stderr)
        return 1
    print(
        f"Verdict : {_LABEL_FR[result['label']]}" + ("" if result["complete"] else " (incomplet)")
    )
    print(f"Rapport : {out.with_suffix('.md')}")
    print(f"Chiffres : {out}")
    return 0
