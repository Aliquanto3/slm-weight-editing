import hashlib
import json
from pathlib import Path

import pytest

import slm_weight_editing
from slm_weight_editing.verdict import DEFAULT_GUARDRAILS

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / DEFAULT_GUARDRAILS


def score_row(track, cat, a, b, diff=None, lo=None, hi=None):
    """Ligne bench de compare-edits : A original, B édité, diff = A - B."""
    d = a - b if diff is None else diff
    return {
        "track": track,
        "category": cat,
        "missing": None,
        "score": {
            "a": a,
            "b": b,
            "diff": d,
            "ci_low": d - 0.05 if lo is None else lo,
            "ci_high": d + 0.05 if hi is None else hi,
        },
        "truncation": None,
    }


def compare_json(trunc_drop=0.30, trunc_lo=0.20, rows=None):
    on = score_row("think_on", "global", 0.50, 0.55)
    on["truncation"] = {
        "a": 0.5,
        "b": 0.5 - trunc_drop,
        "diff": trunc_drop,
        "ci_low": trunc_lo,
        "ci_high": trunc_drop + 0.1,
    }
    off = score_row("think_off", "global", 0.60, 0.60, diff=0.0, lo=-0.05, hi=0.05)
    cats = (
        rows
        if rows is not None
        else [score_row("think_on", "code", 0.5, 0.5, diff=0.0, lo=-0.05, hi=0.05)]
    )
    return {"labels": {"a": "o", "b": "e"}, "weights": {}, "bench": [on, off, *cats]}


def paired_json(label="rnd", only_a=2, only_b=20, p=0.001, track="think_on"):
    return {
        "schema": "slm-weight-editing/paired-v1",
        "label_a": label,
        "label_b": "edit",
        "tracks": [{"track": track, "success": {"only_a": only_a, "only_b": only_b, "p_exact": p}}],
    }


def drift_json(kl=0.01, ppl=1.01, kl_q8=None):
    v = {"name": "bf16", "kl_mean": kl, "kl_p95": 0.1, "ppl_ratio": ppl}
    return {"schema": "slm-weight-editing/drift-v1", "variants": [v]}


def dump(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return str(path)


def run(tmp_path, compare=None, controls=("default",), drift="default", extra=(), guard=None):
    args = ["verdict", "--compare", dump(tmp_path / "c.json", compare or compare_json())]
    args += [
        "--guardrails",
        str(guard or GUARD),
        "--label",
        "ed",
        "--out",
        str(tmp_path / "v.json"),
    ]
    if controls == ("default",):
        controls = (paired_json(),)
    for i, c in enumerate(controls):
        args += ["--control", dump(tmp_path / f"p{i}.json", c)]
    if drift == "default":
        drift = drift_json()
    if drift is not None:
        args += ["--drift", dump(tmp_path / "d.json", drift)]
    code = slm_weight_editing.main(args + list(extra))
    out = tmp_path / "v.json"
    return code, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def crit(res, name):
    return next(c for c in res["criteria"] if c["name"] == name)


def test_corrigee(tmp_path):
    code, res = run(tmp_path)
    assert code == 0
    assert res["label"] == "corrigee" and res["complete"] is True and res["missing"] == []
    assert res["schema"] == "slm-weight-editing/verdict-v1"
    assert (tmp_path / "v.md").read_text(encoding="utf-8").startswith("# Verdict : ed")


def test_garde_fous_hash_et_pas_de_chemin(tmp_path):
    _, res = run(tmp_path)
    assert res["guardrails"]["sha256"] == hashlib.sha256(GUARD.read_bytes()).hexdigest()
    assert res["guardrails"]["file"] == "garde-fous-s2.json"
    text = (tmp_path / "v.json").read_text(encoding="utf-8") + (tmp_path / "v.md").read_text(
        encoding="utf-8"
    )
    assert str(tmp_path) not in text and "Users" not in text


@pytest.mark.parametrize("kl,label", [(0.05, "degats_collateraux"), (0.5, "cassee")])
def test_kl(tmp_path, kl, label):
    _, res = run(tmp_path, drift=drift_json(kl=kl))
    assert res["label"] == label


def test_ppl_limites(tmp_path):
    assert run(tmp_path, drift=drift_json(ppl=1.03))[1]["label"] == "degats_collateraux"
    assert run(tmp_path, drift=drift_json(ppl=1.25))[1]["label"] == "cassee"
    assert run(tmp_path, drift=drift_json(ppl=1.02))[1]["label"] == "corrigee"


def test_score_en_baisse_cassee_quoi_quil_arrive(tmp_path):
    cmp = compare_json()
    cmp["bench"][0] = score_row("think_on", "global", 0.60, 0.52, diff=0.08, lo=0.03, hi=0.13)
    cmp["bench"][0]["truncation"] = compare_json()["bench"][0]["truncation"]
    _, res = run(tmp_path, compare=cmp)
    assert res["label"] == "cassee"
    _, res = run(tmp_path, compare=cmp, controls=(), drift=None)
    assert res["label"] == "cassee" and res["complete"] is False
    assert crit(res, "cassee_score:think_on")["value"] == pytest.approx(0.08)


def test_baisse_non_significative_ne_casse_pas(tmp_path):
    cmp = compare_json()
    keep = cmp["bench"][0]["truncation"]
    cmp["bench"][0] = score_row("think_on", "global", 0.60, 0.52, diff=0.08, lo=-0.02, hi=0.18)
    cmp["bench"][0]["truncation"] = keep
    assert run(tmp_path, compare=cmp)[1]["label"] == "corrigee"


def test_sans_temoin_inoperante(tmp_path):
    _, res = run(tmp_path, controls=())
    assert res["label"] == "inoperante" and res["complete"] is False
    assert "temoin" in res["missing"]


def test_sans_derive_incomplet(tmp_path):
    _, res = run(tmp_path, drift=None)
    assert res["label"] == "inoperante" and res["complete"] is False
    assert "degat_kl" in res["missing"] and "cassee_ppl" in res["missing"]
    assert crit(res, "degat_kl")["result"] == "missing"


@pytest.mark.parametrize(
    "ctl",
    [
        paired_json(only_a=20, only_b=2, p=0.001),  # le témoin fait mieux
        paired_json(only_a=5, only_b=9, p=0.4),
        paired_json(only_a=5, only_b=9, p=0.05),  # borne : p < 0,05 strict
    ],
)
def test_temoin_non_battu(tmp_path, ctl):
    _, res = run(tmp_path, controls=(ctl,))
    assert crit(res, "temoin:rnd")["result"] == "fail"
    assert res["label"] == "inoperante" and res["complete"] is True


def test_deux_temoins_un_seul_battu(tmp_path):
    _, res = run(tmp_path, controls=(paired_json("t1"), paired_json("t2", p=0.2)))
    assert crit(res, "temoin:t1")["result"] == "pass"
    assert res["label"] == "inoperante"


def test_defaut_non_corrige(tmp_path):
    _, res = run(tmp_path, compare=compare_json(trunc_drop=0.10, trunc_lo=0.02))
    assert crit(res, "defaut_tronque")["result"] == "fail"
    assert res["label"] == "inoperante"
    # baisse suffisante mais IC qui touche zéro
    _, res = run(tmp_path, compare=compare_json(trunc_drop=0.20, trunc_lo=-0.01))
    assert res["label"] == "inoperante"
    _, res = run(tmp_path, compare=compare_json(trunc_drop=0.15, trunc_lo=0.01))
    assert res["label"] == "corrigee"


def test_degat_sans_benefice_n_est_pas_inoperante(tmp_path):
    _, res = run(
        tmp_path, compare=compare_json(trunc_drop=0.0, trunc_lo=-0.1), drift=drift_json(kl=0.05)
    )
    assert res["label"] == "degats_collateraux"


def test_degat_score_sans_raisonnement_newcombe(tmp_path):
    cmp = compare_json()
    cmp["bench"][1] = score_row("think_off", "global", 0.60, 0.57, diff=0.03, lo=0.01, hi=0.05)
    _, res = run(tmp_path, compare=cmp)
    assert res["label"] == "degats_collateraux"
    assert crit(res, "degat_score_sans_raisonnement")["source"] == "newcombe"


def test_categorie_en_recul_newcombe(tmp_path):
    cat = score_row("think_on", "code", 0.5, 0.4, diff=0.1, lo=0.02, hi=0.18)
    _, res = run(tmp_path, compare=compare_json(rows=[cat]))
    assert res["label"] == "degats_collateraux"
    c = crit(res, "degat_categories")
    assert c["detail"]["categories_en_recul"] == ["think_on/code"]
    assert c["source"] == "newcombe"
    ok = score_row("think_on", "code", 0.5, 0.4, diff=0.1, lo=-0.02, hi=0.18)
    assert run(tmp_path, compare=compare_json(rows=[ok]))[1]["label"] == "corrigee"


# --- summary.json du banc ---------------------------------------------------------------


def summary(leader, other, diff, reject, usage="code", track="think_on", models=None):
    models = models or [leader, other]
    return {
        "schema": "qb.report/1",
        "tracks": [
            {
                "track": track,
                "scopes": [
                    {
                        "usage": usage,
                        "leader": leader,
                        "models": [{"model": m} for m in models],
                        "comparisons": [{"model": other, "diff": diff, "reject": reject}],
                    }
                ],
            }
        ],
    }


def run_summary(tmp_path, summ):
    cat = score_row(
        "think_on", "code", 0.5, 0.4, diff=0.1, lo=0.02, hi=0.18
    )  # Newcombe dirait recul
    extra = [
        "--summary",
        dump(tmp_path / "s.json", summ),
        "--edit-tag",
        "edit",
        "--original-tag",
        "orig",
    ]
    return run(tmp_path, compare=compare_json(rows=[cat]), extra=extra)


def test_summary_edite_meneur_original_pire_pas_de_degat(tmp_path):
    # meneur = édité, diff = édité - original = +0,1 ; reject vrai : l'édité fait mieux.
    code, res = run_summary(tmp_path, summary("edit", "orig", 0.1, True))
    assert code == 0 and res["label"] == "corrigee"
    assert crit(res, "degat_categories")["source"] == "bench_holm"


def test_summary_original_meneur_degat(tmp_path):
    # meneur = original : diff = original - édité = +0,1 : l'édité recule, reject vrai.
    _, res = run_summary(tmp_path, summary("orig", "edit", 0.1, True))
    assert res["label"] == "degats_collateraux"
    assert crit(res, "degat_categories")["detail"]["categories_en_recul"] == ["think_on/code"]


def test_summary_edite_meneur_reject_vrai_original_meilleur(tmp_path):
    # diff négatif avec l'édité meneur : cas incohérent mais le signe est lu, pas supposé.
    _, res = run_summary(tmp_path, summary("edit", "orig", -0.1, True))
    assert res["label"] == "degats_collateraux"


def test_summary_reject_faux_pas_de_degat(tmp_path):
    _, res = run_summary(tmp_path, summary("orig", "edit", 0.1, False))
    assert res["label"] == "corrigee"


def test_summary_sans_tag_code_2(tmp_path):
    code, res = run_summary(tmp_path, summary("orig", "autre", 0.1, True))
    assert code == 2 and res is None


def test_summary_sans_tags_demandes_code_2(tmp_path):
    summ = dump(tmp_path / "s.json", summary("orig", "edit", 0.1, True))
    code, res = run(tmp_path, extra=["--summary", summ])
    assert code == 2 and res is None


# --- entrées invalides ------------------------------------------------------------------


def test_temoin_mauvais_schema(tmp_path):
    bad = paired_json()
    bad["schema"] = "autre"
    code, res = run(tmp_path, controls=(bad,))
    assert code == 2 and res is None


def test_derive_mauvais_schema_ou_illisible(tmp_path):
    bad = drift_json()
    bad["schema"] = "autre"
    assert run(tmp_path, drift=bad)[0] == 2
    assert (
        slm_weight_editing.main(
            [
                "verdict",
                "--compare",
                str(tmp_path / "absent.json"),
                "--out",
                str(tmp_path / "x.json"),
            ]
        )
        == 2
    )


def test_compare_sans_banc_code_2(tmp_path):
    cmp = compare_json()
    cmp["bench"] = None
    code, res = run(tmp_path, compare=cmp)
    assert code == 2 and res is None


def test_garde_fous_invalides(tmp_path):
    g = json.loads(GUARD.read_text(encoding="utf-8"))
    g["schema"] = "autre"
    assert run(tmp_path, guard=dump(tmp_path / "g.json", g))[0] == 2
    g = json.loads(GUARD.read_text(encoding="utf-8"))
    del g["damage"]["kl_mean_max"]
    assert run(tmp_path, guard=dump(tmp_path / "g.json", g))[0] == 2


# --- usage pratique et seuils non codés en dur ------------------------------------------


def test_usage_pratique(tmp_path):
    _, res = run(tmp_path)
    # édité avec raisonnement 0,55 contre original sans raisonnement 0,60
    assert res["practical_use"] == {
        "edit_with_reasoning": 0.55,
        "original_without_reasoning": 0.60,
        "holds": False,
    }
    cmp = compare_json()
    cmp["bench"][0]["score"]["b"] = 0.70
    _, res = run(tmp_path, compare=cmp)
    assert res["practical_use"]["holds"] is True
    assert res["label"] == "corrigee"  # ligne à part : n'entre pas dans l'étiquette


def test_seuil_modifie_change_le_verdict(tmp_path):
    g = json.loads(GUARD.read_text(encoding="utf-8"))
    g["damage"]["kl_mean_max"] = 0.005
    gp = dump(tmp_path / "g.json", g)
    _, res = run(tmp_path, guard=gp)
    assert res["label"] == "degats_collateraux"
    assert res["guardrails"]["sha256"] == hashlib.sha256(Path(gp).read_bytes()).hexdigest()
    g = json.loads(GUARD.read_text(encoding="utf-8"))
    g["defect"]["truncation_drop_min"] = 0.5
    _, res = run(tmp_path, guard=dump(tmp_path / "g2.json", g))
    assert res["label"] == "inoperante"


def test_valeurs_du_json_figees():
    g = json.loads(GUARD.read_text(encoding="utf-8"))
    assert g["schema"] == "slm-weight-editing/guardrails-v1"
    assert (g["fixed_at"], g["session"]) == ("2026-12-20", "s2")
    assert g["defect"] == {"truncation_drop_min": 0.15, "truncation_change_ci_high_max": 0.0}
    assert g["damage"] == {"kl_mean_max": 0.03, "ppl_ratio_max": 1.02}
    assert g["broken"] == {"score_drop_min": 0.05, "kl_mean_max": 0.3, "ppl_ratio_max": 1.2}
    assert g["control"]["alpha"] == 0.05


# --- Mesures absentes et entrées malformées (revue) -------------------------------------


def test_categorie_d_un_seul_cote_est_une_mesure_absente(tmp_path):
    ok = score_row("think_on", "code", 0.5, 0.5, diff=0.0, lo=-0.05, hi=0.05)
    half = {"track": "think_on", "category": "math", "score": None, "truncation": None}
    for side in ("A", "B"):
        _, res = run(tmp_path, compare=compare_json(rows=[ok, half | {"missing": side}]))
        assert res["label"] == "inoperante" and res["complete"] is False
        assert "categorie:think_on/math" in res["missing"]


def test_categorie_sans_intervalle_est_une_mesure_absente(tmp_path):
    ok = score_row("think_on", "code", 0.5, 0.5, diff=0.0, lo=-0.05, hi=0.05)
    bare = {"track": "think_off", "category": "math", "score": None, "missing": None}
    _, res = run(tmp_path, compare=compare_json(rows=[ok, bare]))
    assert res["complete"] is False and "categorie:think_off/math" in res["missing"]


def test_temoin_sans_paire_est_absent(tmp_path):
    c = paired_json()
    c["tracks"][0]["success"] |= {"n": 0}
    _, res = run(tmp_path, controls=(c,))
    assert res["label"] == "inoperante" and "temoin:rnd" in res["missing"]


@pytest.mark.parametrize("tracks", [["x"], [{"track": "think_on", "success": {"p_exact": 0.0}}]])
def test_temoin_malforme(tmp_path, tracks):
    c = paired_json() | {"tracks": tracks}
    code, res = run(tmp_path, controls=(c,))
    if tracks == ["x"]:
        assert code == 2 and res is None
    else:
        assert code == 0 and "temoin:rnd" in res["missing"]


def test_meneur_tiers_source_mixte(tmp_path):
    _, res = run_summary(
        tmp_path, summary("autre", "orig", 0.1, True, models=["autre", "orig", "edit"])
    )
    assert res["category_source"].startswith("mixte")
    assert crit(res, "degat_categories")["source"] == "newcombe"


# --- Contrat : sorties réelles de compare-edits et de paired-test -----------------------


def _summary_two_models(path, orig, edit):
    """summary.json qb.report/1 : (moyenne, ic bas, ic haut, tronqués) par modèle."""
    tracks = {}
    for (track, usage), (o, e) in {k: (orig[k], edit[k]) for k in orig}.items():
        scope = {
            "usage": None if usage == "global" else usage,
            "leader": "orig",
            "models": [
                {"model": "orig", "mean": o[0], "ci_low": o[1], "ci_high": o[2]}
                | {"graded": 100, "truncated": o[3]},
                {"model": "edit", "mean": e[0], "ci_low": e[1], "ci_high": e[2]}
                | {"graded": 100, "truncated": e[3]},
            ],
            "comparisons": [],
        }
        tracks.setdefault(track, []).append(scope)
    data = {
        "schema": "qb.report/1",
        "tracks": [{"track": t, "scopes": s} for t, s in tracks.items()],
    }
    return dump(path, data)


def _real_compare(tmp_path, edit_math=(0.50, 0.45, 0.55, 0)):
    from slm_weight_editing.compare_edits import compare_summaries, read_summary

    orig = {
        ("think_on", "global"): (0.50, 0.45, 0.55, 40),
        ("think_off", "global"): (0.60, 0.55, 0.65, 0),
        ("think_on", "math"): (0.50, 0.45, 0.55, 0),
    }
    edit = {
        ("think_on", "global"): (0.55, 0.50, 0.60, 5),
        ("think_off", "global"): (0.60, 0.55, 0.65, 0),
        ("think_on", "math"): edit_math,
    }
    s = _summary_two_models(tmp_path / "summary.json", orig, edit)
    bench = compare_summaries(read_summary(s, "orig"), read_summary(s, "edit"))
    return {"labels": {"a": "orig", "b": "edit"}, "weights": {}, "bench": bench}


def _real_paired(better: bool):
    from slm_weight_editing.paired import paired_tracks

    a, b = {}, {}
    for i in range(30):
        ok_ctl, ok_edit = (i < 3, i < 25) if better else (i < 25, i < 3)
        for d, ok in ((a, ok_ctl), (b, ok_edit)):
            d[(f"q{i}", "think_on", 0)] = {
                "status": "ok",
                "score": float(ok),
                "success": ok,
            }
    tracks = paired_tracks(a, b)
    return {
        "schema": "slm-weight-editing/paired-v1",
        "label_a": "rnd",
        "label_b": "edit",
        "tracks": tracks,
    }


def test_contrat_sorties_reelles_corrigee(tmp_path):
    _, res = run(tmp_path, compare=_real_compare(tmp_path), controls=(_real_paired(True),))
    assert res["label"] == "corrigee" and res["complete"] is True
    assert crit(res, "defaut_tronque")["value"] == pytest.approx(0.35)


def test_contrat_sens_ab_temoin_et_categorie(tmp_path):
    # Témoin meilleur que l'édité : sens A/B de paired-v1 verrouillé.
    _, res = run(tmp_path, compare=_real_compare(tmp_path), controls=(_real_paired(False),))
    assert res["label"] == "inoperante" and crit(res, "temoin:rnd")["result"] == "fail"
    # Catégorie en net recul chez l'édité (B) : sens A/B de compare-edits verrouillé.
    cmp = _real_compare(tmp_path, edit_math=(0.20, 0.15, 0.25, 0))
    _, res = run(tmp_path, compare=cmp, controls=(_real_paired(True),))
    assert crit(res, "degat_categories")["detail"]["categories_en_recul"] == ["think_on/math"]
