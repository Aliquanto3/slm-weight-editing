import json

import pytest

import slm_weight_editing
from slm_weight_editing.paired import PairedError, mcnemar_exact, read_scores

H = [f"{i:064x}" for i in range(40)]


def row(h, track="think_on", seed=0, status="ok", score=1.0, success=True):
    return {
        "schema": "qb.score/1",
        "question_hash": h,
        "model": "m",
        "digest": "d",
        "track": track,
        "seed": seed,
        "status": status,
        "score": score,
        "success": success,
        "metrics": {},
    }


def write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def run(tmp_path, a, b, *extra):
    out = tmp_path / "res" / "o.json"
    rc = slm_weight_editing.main(
        ["paired-test", "--scores-a", str(a), "--scores-b", str(b), "--out", str(out), *extra]
    )
    return rc, out


def test_mcnemar_values():
    assert mcnemar_exact(1, 5) == 0.21875
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    big = mcnemar_exact(4000, 4300)
    assert 0 < big < 0.01


def test_discordance_counts_and_privacy(tmp_path):
    a, b = [], []
    for i in range(20):  # 1 seul-A, 5 seul-B, 6 deux, 8 aucun
        sa = i == 0 or 1 <= i <= 6 and False or 6 <= i < 12
        sb = (1 <= i <= 5) or 6 <= i < 12
        a.append(row(H[i], success=sa or i == 0, score=0.5 if (sa or i == 0) else 0.0))
        b.append(row(H[i], success=sb, score=0.9 if sb else 0.1))
    # unités à success null : hors du test de succès ; score null : hors de l'écart
    a.append(row(H[30], success=None, status="awaiting_judgment", score=None))
    b.append(row(H[30], success=None, status="awaiting_judgment", score=None))
    a.append(row(H[31], success=None, score=0.4))
    b.append(row(H[31], success=True, score=0.6))
    rc, out = run(tmp_path, write(tmp_path / "a.jsonl", a), write(tmp_path / "b.jsonl", b))
    assert rc == 0
    res = json.loads(out.read_text())
    assert res["schema"] == "slm-weight-editing/paired-v1" and res["set_hash"] is None
    assert res["bootstrap"] == {"resamples": 2000, "seed": 20261220}
    (t,) = res["tracks"]
    s = t["success"]
    assert (s["n"], s["both"], s["only_a"], s["only_b"], s["neither"]) == (20, 6, 1, 5, 8)
    assert s["p_exact"] == 0.21875
    assert t["n_units"] == 22
    assert t["score"]["n"] == 21  # 22 unités - 1 sans score des deux côtés
    assert t["score"]["ci_low"] <= t["score"]["diff"] <= t["score"]["ci_high"]
    assert t["truncation"]["p_exact"] == 1.0 and t["truncation"]["only_a"] == 0
    text = out.read_text() + out.with_suffix(".md").read_text()
    assert not any(h in text for h in H)
    assert str(tmp_path) not in text


def test_no_discordance_and_truncation(tmp_path):
    a = [row(H[i], success=True) for i in range(4)]
    b = [row(H[i], success=True) for i in range(4)]
    rc, out = run(tmp_path, write(tmp_path / "a.jsonl", a), write(tmp_path / "b.jsonl", b))
    assert rc == 0
    t = json.loads(out.read_text())["tracks"][0]
    assert t["success"]["p_exact"] == 1.0 and t["score"]["diff"] == 0.0
    a = [row(H[i], status="truncated", score=0.0, success=False) for i in range(3)]
    b = [row(H[i]) for i in range(3)]
    rc, out = run(tmp_path, write(tmp_path / "a.jsonl", a), write(tmp_path / "b.jsonl", b))
    t = json.loads(out.read_text())["tracks"][0]
    assert t["truncation"]["only_a"] == 3 and t["truncation"]["p_exact"] == 0.25
    assert t["score"]["diff"] == 1.0


def test_tracks_are_separate_and_unmatched_units_ignored(tmp_path):
    a = [row(H[0], "think_on"), row(H[0], "think_off", success=False), row(H[1])]
    b = [row(H[0], "think_on"), row(H[0], "think_off", success=True), row(H[9])]
    rc, out = run(tmp_path, write(tmp_path / "a.jsonl", a), write(tmp_path / "b.jsonl", b))
    tracks = {t["track"]: t for t in json.loads(out.read_text())["tracks"]}
    assert tracks["think_on"]["n_units"] == 1 and tracks["think_off"]["success"]["only_b"] == 1
    assert (tracks["think_on"]["unmatched_a"], tracks["think_on"]["unmatched_b"]) == (1, 1)
    assert (tracks["think_off"]["unmatched_a"], tracks["think_off"]["unmatched_b"]) == (0, 0)
    assert "1 chez A seul, 1 chez B seul" in out.with_suffix(".md").read_text(encoding="utf-8")


def test_track_without_common_unit(tmp_path):
    a = [row(H[0], "think_on"), row(H[1], "think_off")]
    b = [row(H[0], "think_on")]
    rc, out = run(tmp_path, write(tmp_path / "a.jsonl", a), write(tmp_path / "b.jsonl", b))
    assert rc == 0
    off = next(t for t in json.loads(out.read_text())["tracks"] if t["track"] == "think_off")
    assert off["n_units"] == 0 and off["unmatched_a"] == 1
    assert off["success"]["n"] == 0 and off["success"]["p_exact"] == 1.0
    assert off["success"]["rate_a"] is None and off["score"]["n"] == 0


def test_set_hash_mismatch_refused(tmp_path, capsys):
    a = write(tmp_path / "a.jsonl", [row(H[0])])
    for name, h in (("sa", "1" * 64), ("sb", "2" * 64)):
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"schema": "qb.report/1", "set": {"id": "x", "hash": h}})
        )
    rc, out = run(
        tmp_path,
        a,
        a,
        "--summary-a",
        str(tmp_path / "sa.json"),
        "--summary-b",
        str(tmp_path / "sb.json"),
    )
    assert rc == 2 and not out.exists()
    assert "set.hash" in capsys.readouterr().err
    rc, out = run(
        tmp_path,
        a,
        a,
        "--summary-a",
        str(tmp_path / "sa.json"),
        "--summary-b",
        str(tmp_path / "sa.json"),
    )
    assert rc == 0 and json.loads(out.read_text())["set_hash"] == "1" * 64


def test_bad_lines_refused(tmp_path):
    p = write(tmp_path / "x.jsonl", [row(H[0]), row(H[0])])
    with pytest.raises(PairedError, match="en double"):
        read_scores(p)
    r = row(H[0])
    del r["track"]
    with pytest.raises(PairedError, match="champs"):
        read_scores(write(tmp_path / "y.jsonl", [r]))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"success": None, "drop": "success"}, "champs"),
        ({"seed": "1"}, "seed"),
        ({"seed": 1.5}, "seed"),
        ({"seed": True}, "seed"),
        ({"score": True}, "score"),
    ],
)
def test_malformed_fields_exit_2(tmp_path, capsys, change, message):
    r = row(H[0]) | {k: v for k, v in change.items() if k != "drop"}
    if "drop" in change:
        del r[change["drop"]]
    good = write(tmp_path / "b.jsonl", [row(H[0])])
    rc, out = run(tmp_path, write(tmp_path / "a.jsonl", [r]), good)
    assert rc == 2 and not out.exists()
    assert message in capsys.readouterr().err


def test_several_seeds_per_question_refused(tmp_path):
    p = write(tmp_path / "x.jsonl", [row(H[0], seed=0), row(H[0], seed=1)])
    with pytest.raises(PairedError, match="plusieurs graines"):
        read_scores(p)
    ok = write(tmp_path / "z.jsonl", [row(H[0], seed=0), row(H[0], "think_off", seed=1)])
    assert len(read_scores(ok)) == 2


def test_bootstrap_is_deterministic(tmp_path):
    a = [row(H[i], score=(i % 3) / 2) for i in range(12)]
    b = [row(H[i], score=(i % 4) / 3) for i in range(12)]
    pa, pb = write(tmp_path / "a.jsonl", a), write(tmp_path / "b.jsonl", b)
    _, o1 = run(tmp_path, pa, pb)
    first = o1.read_text()
    _, o2 = run(tmp_path, pa, pb)
    assert first == o2.read_text()
