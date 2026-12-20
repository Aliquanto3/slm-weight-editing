import hashlib
import json

import numpy as np
import pytest
from conftest import bf16_to_f32, to_bf16, write_safetensors

import slm_weight_editing
from slm_weight_editing.freeze import _pack_values, compute_tensor_diff, load_diff
from slm_weight_editing.random_control import to_dtype_bits
from slm_weight_editing.safetensors_file import open_checkpoint

BF, F32 = "l.bf", "l.f32"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_ckpt(path, tensors):
    """Un dossier avec un fichier BF16 et un fichier F32 (dtypes distincts par fichier)."""
    path.mkdir()
    write_safetensors(path / "a.safetensors", {BF: tensors[BF]}, dtype="BF16")
    write_safetensors(path / "b.safetensors", {F32: tensors[F32]}, dtype="F32")
    (path / "config.json").write_text("{}")
    return path


@pytest.fixture
def frozen(tmp_path):
    rng = np.random.default_rng(3)
    bf = to_bf16(rng.normal(size=(20, 30)).astype(np.float32))
    f32 = rng.normal(size=(15, 16)).astype(np.float32)
    orig = _write_ckpt(tmp_path / "orig", {BF: bf, F32: f32})
    bf_idx = np.sort(rng.choice(bf.size, 30, replace=False))
    f_idx = np.sort(rng.choice(f32.size, 12, replace=False))
    bf_new, f_new = bf.copy().ravel(), f32.copy().ravel()
    bf_new[bf_idx] = to_bf16(bf_to_f32(bf.ravel()[bf_idx]) + 0.5)
    f_new[f_idx] += 0.3
    work = _write_ckpt(
        tmp_path / "work", {BF: bf_new.reshape(bf.shape), F32: f_new.reshape(15, 16)}
    )
    parts = compute_tensor_diff(open_checkpoint(orig), open_checkpoint(work))
    entries, packed = _pack_values(parts)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "diff.bin").write_bytes(packed)
    meta = {
        "format": "slm-weight-editing/edit-diff-v2",
        "session_id": "s",
        "base_revision": "rev",
        "budget": 5,
        "journal": {"file": "journal.jsonl", "sha256": "0" * 64},
        "max_changed_share": 0.5,
        "values_file": {"name": "diff.bin", "sha256": _sha(packed), "bytes": len(packed)},
        "detached_lm_head": None,
        "tensors": entries,
        "files_changed": [],
    }
    (tmp_path / "src" / "diff.json").write_text(json.dumps(meta))
    return tmp_path, orig, tmp_path / "src" / "diff.json"


def bf_to_f32(x):
    return bf16_to_f32(x)


def run(*argv):
    return slm_weight_editing.main(["random-control", *argv])


def test_same_support_norm_and_replay(frozen, tmp_path, capsys):
    root, orig, diff = frozen
    out = root / "ctl"
    assert run("--diff", str(diff), "--original", str(orig), "--seed", "1", "--out", str(out)) == 0
    src, _ = load_diff(diff)
    ctl, values = load_diff(out / "diff.json")
    assert ctl["control"]["kind"] == "random" and ctl["control"]["mode"] == "same-support"
    assert ctl["control"]["seed"] == 1
    assert ctl["control"]["source_diff_sha256"] == _sha(diff.read_bytes())
    tol = {BF: 0.02, F32: 0.01}
    for t in ctl["control"]["tensors"]:
        assert abs(t["obtained_norm"] - t["target_norm"]) <= tol[t["name"]] * t["target_norm"]
        assert t["rounded_away"] >= 0
    # Mêmes indices que la source (aucun élément ne sort ici : deltas bien plus grands que l'ulp).
    from slm_weight_editing.freeze import _entry_arrays

    _, sv = load_diff(diff)
    by_src = {e["name"]: e for e in src["tensors"]}
    for e in ctl["tensors"]:
        i_ctl, _ = _entry_arrays(e, values)
        i_src, _ = _entry_arrays(by_src[e["name"]], sv)
        assert i_ctl.tolist() == i_src.tolist()
    # Rejeu par apply-diff : sha256 après du diff témoin.
    res = tmp_path / "replayed"
    assert (
        slm_weight_editing.main(
            [
                "apply-diff",
                "--diff",
                str(out / "diff.json"),
                "--original",
                str(orig),
                "--out",
                str(res),
            ]
        )
        == 0
    )
    got = open_checkpoint(res)
    for e in ctl["tensors"]:
        assert _sha(got[e["name"]].read_bytes()) == e["sha256_after"]
    assert "norme visée" in capsys.readouterr().out


def test_same_seed_identical_other_seed_differs(frozen):
    root, orig, diff = frozen
    for name, seed in (("a", "7"), ("b", "7"), ("c", "8")):
        assert (
            run(
                "--diff",
                str(diff),
                "--original",
                str(orig),
                "--seed",
                seed,
                "--out",
                str(root / name),
            )
            == 0
        )
    for f in ("diff.json", "diff.bin"):
        assert (root / "a" / f).read_bytes() == (root / "b" / f).read_bytes()
    assert (root / "a" / "diff.bin").read_bytes() != (root / "c" / "diff.bin").read_bytes()


def _single(tmp_path, base, new, *, dtype="F32", cap=0.1):
    """Original et diff source (plafond `cap`, comme le gel) d'un seul tenseur `w`."""
    orig, work, d = tmp_path / "o", tmp_path / "w", tmp_path / "d"
    for folder, arr in ((orig, base), (work, new)):
        folder.mkdir()
        write_safetensors(folder / "m.safetensors", {"w": arr}, dtype=dtype)
    entries, packed = _pack_values(
        compute_tensor_diff(open_checkpoint(orig), open_checkpoint(work))
    )
    d.mkdir()
    (d / "diff.bin").write_bytes(packed)
    meta = {
        "format": "slm-weight-editing/edit-diff-v2",
        "max_changed_share": cap,
        "values_file": {"name": "diff.bin", "sha256": _sha(packed), "bytes": len(packed)},
        "tensors": entries,
        "files_changed": [],
    }
    (d / "diff.json").write_text(json.dumps(meta))
    return orig, d / "diff.json"


def test_rank1_is_rank_one_with_same_norm(tmp_path):
    # Plafond réel du gel (10 %) : éléments touchés groupés dans un bloc de 5 x 6 sur 40 x 40.
    rng = np.random.default_rng(8)
    base = rng.normal(size=(40, 40)).astype(np.float32)
    new = base.copy()
    new[10:15:2, 7:13] += 0.3
    new[14, 9] -= 0.2
    orig, diff = _single(tmp_path, base, new)
    out = tmp_path / "r1"
    common = ["--diff", str(diff), "--original", str(orig), "--seed", "2"]
    assert run(*common, "--mode", "rank1", "--out", str(out)) == 0
    ctl, _ = load_diff(out / "diff.json")
    assert ctl["control"]["mode"] == "rank1"
    res = tmp_path / "res"
    apply = ["apply-diff", "--diff", str(out / "diff.json"), "--original", str(orig)]
    assert slm_weight_editing.main([*apply, "--out", str(res)]) == 0
    before, after = open_checkpoint(orig)["w"], open_checkpoint(res)["w"]
    d = (
        np.frombuffer(after.read_bytes(), "<f4").astype(np.float64)
        - np.frombuffer(before.read_bytes(), "<f4").astype(np.float64)
    ).reshape(after.shape)
    rows, cols = np.nonzero(d)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (10, 14, 7, 12)
    block = d[10:15, 7:13]
    s = np.linalg.svd(block, compute_uv=False)
    assert s[1] < 1e-6 * s[0]
    t = ctl["control"]["tensors"][0]
    assert np.linalg.norm(d) == pytest.approx(t["target_norm"], rel=1e-5)


def test_rank1_refuses_block_over_source_cap(tmp_path, capsys):
    # Deux coins d'une matrice 40 x 40 : bloc englobant de 1 600 éléments, plafond 10 %.
    base = np.random.default_rng(9).normal(size=(40, 40)).astype(np.float32)
    new = base.copy()
    new[0, 0] += 1.0
    new[39, 39] += 1.0
    orig, diff = _single(tmp_path, base, new)
    common = ["--diff", str(diff), "--original", str(orig), "--seed", "1"]
    assert run(*common, "--mode", "rank1", "--out", str(tmp_path / "c")) == 2
    assert "plafond 10%" in capsys.readouterr().err
    assert not (tmp_path / "c").exists()
    assert run(*common, "--out", str(tmp_path / "s")) == 0  # same-support reste sous le plafond


def test_negative_seed_refused(tmp_path):
    base = np.arange(1, 101, dtype=np.float32).reshape(10, 10)
    new = base.copy()
    new[2, 3] += 1
    orig, diff = _single(tmp_path, base, new)
    args = ["--diff", str(diff), "--original", str(orig), "--out", str(tmp_path / "c")]
    assert run(*args, "--seed", "-1") == 2
    assert not (tmp_path / "c").exists()


def test_rank1_refuses_1d(tmp_path):
    orig = tmp_path / "o"
    orig.mkdir()
    base = np.arange(1, 21, dtype=np.float32)
    write_safetensors(orig / "m.safetensors", {"v": base}, dtype="F32")
    work = tmp_path / "w"
    work.mkdir()
    new = base.copy()
    new[3] += 1
    write_safetensors(work / "m.safetensors", {"v": new}, dtype="F32")
    entries, packed = _pack_values(
        compute_tensor_diff(open_checkpoint(orig), open_checkpoint(work))
    )
    d = tmp_path / "d"
    d.mkdir()
    (d / "diff.bin").write_bytes(packed)
    (d / "diff.json").write_text(
        json.dumps(
            {
                "format": "slm-weight-editing/edit-diff-v2",
                "values_file": {"name": "diff.bin", "sha256": _sha(packed), "bytes": len(packed)},
                "tensors": entries,
                "files_changed": [],
            }
        )
    )
    args = [
        "--diff",
        str(d / "diff.json"),
        "--original",
        str(orig),
        "--seed",
        "1",
        "--out",
        str(tmp_path / "out"),
    ]
    assert run(*args, "--mode", "rank1") == 2
    assert not (tmp_path / "out").exists()
    assert run(*args) == 0  # same-support accepte le 1-D


def test_refuses_wrong_original_and_existing_out(frozen, capsys):
    root, orig, diff = frozen
    other = root / "other"
    other.mkdir()
    write_safetensors(other / "a.safetensors", {BF: np.zeros((20, 30), "<u2")}, dtype="BF16")
    write_safetensors(other / "b.safetensors", {F32: np.zeros((15, 16), "<f4")}, dtype="F32")
    assert (
        run("--diff", str(diff), "--original", str(other), "--seed", "1", "--out", str(root / "o1"))
        == 2
    )
    assert "sha256 avant" in capsys.readouterr().err
    assert not (root / "o1").exists()
    full = root / "full"
    full.mkdir()
    (full / "x").write_text("x")
    assert run("--diff", str(diff), "--original", str(orig), "--seed", "1", "--out", str(full)) == 2
    assert "sortie non vide" in capsys.readouterr().err
    assert [p.name for p in full.iterdir()] == ["x"]


def test_refuses_detached_lm_head(frozen, capsys):
    root, orig, diff = frozen
    meta = json.loads(diff.read_text())
    meta["detached_lm_head"] = {
        "source": BF,
        "lm_head": "lm_head.weight",
        "config": {"path": "config.json", "sha256_before": "a", "sha256_after": "b", "keys": []},
    }
    meta["tensors"][0].update(added=True, name="lm_head.weight", source=BF)
    diff.write_text(json.dumps(meta))
    assert (
        run("--diff", str(diff), "--original", str(orig), "--seed", "1", "--out", str(root / "o"))
        == 2
    )
    assert "lm_head" in capsys.readouterr().err
    assert not (root / "o").exists()


def test_rounded_away_elements_leave_the_diff(tmp_path):
    # Poids bf16 ~ 1 (ulp 2^-7) : un delta source minuscule est arrondi vers zéro dans le témoin.
    base = np.ones((8, 8), np.float32)
    orig = tmp_path / "o"
    orig.mkdir()
    write_safetensors(orig / "m.safetensors", {"w": to_bf16(base)}, dtype="BF16")
    new = to_bf16(base).copy().ravel()
    new[[0, 5, 10]] = to_bf16(np.array([1.0078125] * 3, np.float32))  # +1 ulp chacun
    work = tmp_path / "w"
    work.mkdir()
    write_safetensors(work / "m.safetensors", {"w": new.reshape(8, 8)}, dtype="BF16")
    entries, packed = _pack_values(
        compute_tensor_diff(open_checkpoint(orig), open_checkpoint(work))
    )
    d = tmp_path / "d"
    d.mkdir()
    (d / "diff.bin").write_bytes(packed)
    (d / "diff.json").write_text(
        json.dumps(
            {
                "format": "slm-weight-editing/edit-diff-v2",
                "values_file": {"name": "diff.bin", "sha256": _sha(packed), "bytes": len(packed)},
                "tensors": entries,
                "files_changed": [],
            }
        )
    )
    assert (
        run(
            "--diff",
            str(d / "diff.json"),
            "--original",
            str(orig),
            "--seed",
            "4",
            "--out",
            str(tmp_path / "c"),
        )
        == 0
    )
    ctl, _ = load_diff(tmp_path / "c" / "diff.json")
    t = ctl["control"]["tensors"][0]
    assert t["source_changed"] == 3
    assert ctl["tensors"][0]["changed"] == 3 - t["rounded_away"]
    assert t["target_norm"] == pytest.approx(3**0.5 * 2**-7)


def test_bf16_rounding_nearest_even():
    one = np.float64(1.0)
    ulp = 2.0**-7
    got = to_dtype_bits(np.array([one + ulp / 2, one + ulp / 2 * 3, one + ulp * 0.4]), "BF16")
    # 1+ulp/2 : égalité -> pair (1.0) ; 1+1.5ulp : égalité -> pair (1+2ulp) ; 0.4ulp -> 1.0
    assert bf16_to_f32(got).tolist() == [1.0, 1.0 + 2 * ulp, 1.0]
