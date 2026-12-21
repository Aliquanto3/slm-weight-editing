"""drift : KL et perplexité sur un modèle minuscule généré dans le test (CPU, hors ligne)."""

from __future__ import annotations

import hashlib
import json
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slm_weight_editing import drift, freeze, main
from slm_weight_editing.safetensors_file import open_checkpoint

VOCAB = 64
EMBED = "model.embed_tokens.weight"
WORDS = [f"w{i}" for i in range(VOCAB - 1)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("tiny") / "orig"
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(root)
    vocab = {w: i for i, w in enumerate(WORDS)} | {"[UNK]": VOCAB - 1}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(root)
    return root


@pytest.fixture
def corpus(tmp_path) -> Path:
    rng = np.random.default_rng(3)
    words = rng.integers(0, VOCAB - 1, 200)
    path = tmp_path / "heldout" / "derive" / "texte.txt"
    path.parent.mkdir(parents=True)
    path.write_text(" ".join(WORDS[i] for i in words), "utf-8")
    return path


def make_diff(original: Path, out: Path, edit_rows: dict[int, int] | None) -> Path:
    """diff.json (format gelé) : chaque ligne d'embedding de `edit_rows` reçoit le motif bf16."""
    work = out / "work"
    shutil.copytree(original, work)
    base = open_checkpoint(original)
    if edit_rows:
        st = open_checkpoint(work)[EMBED]
        buf = bytearray(st.path.read_bytes())
        row_bytes = 32 * 2
        for row, pattern in edit_rows.items():
            for k in range(32):
                at = st.start + row * row_bytes + 2 * k
                buf[at : at + 2] = np.uint16(pattern).tobytes()
        st.path.write_bytes(bytes(buf))
    pairs = freeze.compute_tensor_diff(base, open_checkpoint(work))
    entries, values = freeze._pack_values(pairs)
    (out / "diff.bin").write_bytes(values)
    meta = {
        "format": freeze.FORMAT,
        "values_file": {
            "name": "diff.bin",
            "sha256": hashlib.sha256(values).hexdigest(),
            "bytes": len(values),
        },
        "detached_lm_head": None,
        "tensors": entries,
        "files_changed": [],
    }
    path = out / "diff.json"
    path.write_text(json.dumps(meta), "utf-8")
    return path


def test_identical_edit_gives_zero_kl_and_unit_ratio(tiny, corpus, tmp_path):
    diff = make_diff(tiny, tmp_path / "d0", None)
    res = drift.drift(tiny, diff, [str(corpus)], window=16, device="cpu")
    assert [v["name"] for v in res["variants"]] == ["bf16", "q8_0"]
    for v in res["variants"]:
        assert abs(v["kl_mean"]) < 1e-6
        assert v["ppl_ratio"] == 1.0
    assert res["requant_kl_mean"] == 0.0


def test_embedding_edit_gives_positive_kl_and_drift_v1(tiny, corpus, tmp_path, capsys):
    diff = make_diff(tiny, tmp_path / "d1", {i: 0x3F80 for i in range(0, 15, 3)})
    out = tmp_path / "res" / "derive.json"
    code = main(
        ["drift", "--original", str(tiny), "--edit-diff", str(diff), "--corpus", str(corpus)]
        + ["--window", "16", "--max-windows", "5", "--device", "cpu", "--out", str(out)]
    )
    assert code == 0
    assert "heldout" not in capsys.readouterr().err  # corpus sous heldout/ : pas d'avertissement
    data = json.loads(out.read_text("utf-8"))
    assert set(data) == {
        "schema", "corpus", "original", "edit", "device", "dtype", "variants", "requant_kl_mean",
    }  # fmt: skip
    assert data["schema"] == "slm-weight-editing/drift-v1"
    raw = corpus.read_bytes()
    assert data["corpus"] == {
        "name": "texte.txt",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "tokens": 80,
        "windows": 5,
        "window": 16,
    }
    assert data["original"] == "orig" and data["device"] == "cpu" and data["dtype"] == "float32"
    assert data["edit"] == hashlib.sha256(diff.read_bytes()).hexdigest()
    assert [v["name"] for v in data["variants"]] == ["bf16", "q8_0"]
    for v in data["variants"]:
        assert set(v) == {"name", "kl_mean", "kl_p95", "ppl_original", "ppl_edit", "ppl_ratio"}
        assert all(isinstance(v[k], float) for k in v if k != "name")
        assert v["kl_mean"] > 0 and v["kl_p95"] >= 0
        assert v["ppl_ratio"] == pytest.approx(v["ppl_edit"] / v["ppl_original"])
    assert data["requant_kl_mean"] > 0
    md = out.with_suffix(".md").read_text("utf-8")
    assert "| bf16 |" in md and "| q8_0 |" in md
    for text in (out.read_text("utf-8"), md):
        assert str(tmp_path) not in text and "w12" not in text


def test_bf16_only_has_null_requant_and_q8_only_too(tiny, corpus, tmp_path):
    diff = make_diff(tiny, tmp_path / "d2", {1: 0x3F80, 2: 0xBF80})
    res = drift.drift(tiny, diff, [str(corpus)], window=16, variants=["bf16"], device="cpu")
    assert [v["name"] for v in res["variants"]] == ["bf16"]
    assert res["requant_kl_mean"] is None
    both = drift.drift(tiny, diff, [str(corpus)], window=16, device="cpu")
    assert both["variants"][0] == res["variants"][0]  # même mesure bf16, reproductible
    q8 = drift.drift(tiny, diff, [str(corpus)], window=16, variants=["q8_0"], device="cpu")
    assert q8["requant_kl_mean"] is None
    assert q8["variants"][0] == both["variants"][1]


def test_cuda_without_gpu_is_refused_and_writes_nothing(
    tiny, corpus, tmp_path, capsys, monkeypatch
):
    from slm_weight_editing import harness

    monkeypatch.setattr(harness, "_cuda_available", lambda: False)
    diff = make_diff(tiny, tmp_path / "d3", None)
    out = tmp_path / "res" / "x.json"
    code = main(
        ["drift", "--original", str(tiny), "--edit-diff", str(diff), "--corpus", str(corpus)]
        + ["--window", "16", "--device", "cuda", "--out", str(out)]
    )
    assert code == 2
    assert "--device cuda refusé : aucun GPU CUDA disponible" in capsys.readouterr().err
    assert not out.parent.exists()


def test_corpus_shorter_than_a_window_is_refused(tiny, corpus, tmp_path, capsys):
    diff = make_diff(tiny, tmp_path / "d4", None)
    out = tmp_path / "res" / "x.json"
    code = main(
        ["drift", "--original", str(tiny), "--edit-diff", str(diff), "--corpus", str(corpus)]
        + ["--window", "512", "--device", "cpu", "--out", str(out)]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "corpus trop court : 200 tokens pour une fenêtre de 512" in err
    assert not out.parent.exists()


def test_corpus_outside_heldout_warns_but_runs(tiny, corpus, tmp_path, capsys):
    diff = make_diff(tiny, tmp_path / "d5", None)
    other = tmp_path / "libre.txt"
    other.write_bytes(corpus.read_bytes())
    out = tmp_path / "r.json"
    code = main(
        ["drift", "--original", str(tiny), "--edit-diff", str(diff), "--corpus", str(other)]
        + ["--window", "16", "--max-windows", "2", "--device", "cpu", "--out", str(out)]
    )
    assert code == 0
    assert "libre.txt n'est pas sous heldout/" in capsys.readouterr().err
    assert json.loads(out.read_text("utf-8"))["corpus"]["windows"] == 2


def test_bad_variants_and_missing_corpus(tiny, tmp_path, capsys):
    diff = make_diff(tiny, tmp_path / "d6", None)
    base = ["drift", "--original", str(tiny), "--edit-diff", str(diff), "--device", "cpu"]
    assert main(base + ["--variants", "fp8", "--corpus", "x.txt"]) == 2
    assert "--variants 'fp8' refusé" in capsys.readouterr().err
    assert main(base) == 2
    assert "--corpus requis" in capsys.readouterr().err


def _oracle(tiny: Path, edited_dir: Path, corpus: Path, window: int, n: int):
    """Calcul indépendant (numpy, float64) de KL(P_o ‖ P_e), p95 et perplexités."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ids = AutoTokenizer.from_pretrained(tiny)(corpus.read_text("utf-8"), add_special_tokens=False)
    ids = ids["input_ids"]

    def logp(path: Path) -> list[np.ndarray]:
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        out = []
        with torch.no_grad():
            for w in range(n):
                x = m(torch.tensor([ids[w * window : (w + 1) * window]])).logits[0, :-1]
                z = x.double().numpy()
                z = z - z.max(-1, keepdims=True)
                out.append(z - np.log(np.exp(z).sum(-1, keepdims=True)))
        return out

    lo, le = logp(tiny), logp(edited_dir)
    tgt = [np.array(ids[w * window + 1 : (w + 1) * window]) for w in range(n)]

    def kl(a, b):
        return np.concatenate([(np.exp(p) * (p - q)).sum(-1) for p, q in zip(a, b, strict=True)])

    def ppl(lp):
        nll = np.concatenate([-p[np.arange(len(t)), t] for p, t in zip(lp, tgt, strict=True)])
        return float(np.exp(nll.mean()))

    return kl(lo, le), kl(le, lo), ppl(lo), ppl(le)


def test_kl_direction_p95_and_ppl_match_independent_oracle(tiny, corpus, tmp_path):
    import torch
    from transformers import AutoModelForCausalLM

    # Sorties piquées (lm_head × 200) : sans cela, la KL d'un modèle aléatoire est presque
    # symétrique et une inversion du sens passerait inaperçue.
    peaked = tmp_path / "peaked"
    shutil.copytree(tiny, peaked)
    m = AutoModelForCausalLM.from_pretrained(peaked, dtype=torch.bfloat16)
    with torch.no_grad():
        m.lm_head.weight.mul_(200)
    m.save_pretrained(peaked)
    diff = make_diff(peaked, tmp_path / "d7", {i: 0x4120 for i in range(0, 12, 2)})  # 10.0
    res = drift.drift(
        peaked, diff, [str(corpus)], window=16, max_windows=5, variants=["bf16"], device="cpu"
    )
    fwd, rev, ppl_o, ppl_e = _oracle(peaked, tmp_path / "d7" / "work", corpus, 16, 5)
    v = res["variants"][0]
    assert fwd.mean() > 1e-2  # régime où le float32 ne pèse pas
    assert v["kl_mean"] == pytest.approx(fwd.mean(), rel=1e-3)
    assert v["kl_p95"] == pytest.approx(np.percentile(fwd, 95), rel=1e-3)
    assert v["ppl_original"] == pytest.approx(ppl_o, rel=1e-5)
    assert v["ppl_edit"] == pytest.approx(ppl_e, rel=1e-5)
    # Le sens compte : KL(édité ‖ original) s'écarte nettement de la valeur publiée.
    assert abs(rev.mean() - fwd.mean()) > 0.05 * fwd.mean()


def test_q8_variant_is_not_rounded_to_bf16_in_float32(tiny, tmp_path):
    import torch

    from slm_weight_editing.q8_0 import dequantize_q8_0
    from slm_weight_editing.report_gguf import quantize_tensor

    diff = make_diff(tiny, tmp_path / "d8", {5: 0x3F80})
    meta, values = freeze.load_diff(diff)
    edited, q8 = drift._edited_tensors(meta, values, open_checkpoint(tiny), ["bf16", "q8_0"])
    after = edited[EMBED][3]
    expect = dequantize_q8_0(
        quantize_tensor(open_checkpoint(tmp_path / "d8" / "work")[EMBED], "f32")
    )
    f32 = drift.variant_states(edited, q8, {EMBED: torch.float32}, "cpu")
    got = f32["q8_0"][EMBED].flatten().numpy()
    assert np.array_equal(got, expect)  # aucune perte : Q8_0 déquantifié tel quel
    rounded = torch.from_numpy(expect).to(torch.bfloat16).float().numpy()
    assert not np.array_equal(got, rounded)  # l'ancien chemin (arrondi bf16) donnerait autre chose
    bf = np.frombuffer(after, np.uint16).astype(np.uint32) << 16
    assert np.array_equal(
        f32["bf16"][EMBED].flatten().numpy(), bf.view(np.float32)
    )  # montée exacte
    ck = drift.variant_states(edited, q8, {EMBED: torch.bfloat16}, "cpu")
    assert ck["q8_0"][EMBED].dtype == torch.bfloat16


SIGILL_CODES = {0xC000001D, -int(signal.SIGILL), 128 + int(signal.SIGILL)}


def run_or_skip_on_sigill(cmd: list[str], timeout: float = 300) -> subprocess.CompletedProcess:
    """Lance `cmd` ; instruction illégale du processeur -> saut lisible, autre échec -> échec.

    Le noyau bf16 CPU de torch peut choisir des instructions (AVX512-BF16/AMX) annoncées mais
    non exécutables par certains processeurs virtualisés de runner : le processus meurt alors
    (Windows 0xC000001D, POSIX SIGILL) et tuerait toute la suite s'il tournait dans pytest.
    """
    # utf-8 + replace : un octet non décodable dans stderr (cp1252 sous Windows) ne doit pas
    # masquer le vrai diagnostic par un UnicodeDecodeError.
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=False,
    )  # fmt: skip
    if proc.returncode in SIGILL_CODES:
        pytest.skip(
            "instruction illégale du processeur du runner sur le calcul bf16 CPU "
            f"(code de retour {proc.returncode})"
        )
    assert proc.returncode == 0, f"sous-processus en échec ({proc.returncode}):\n{proc.stderr}"
    return proc


_DRIFT_SCRIPT = (
    "import json, sys\n"
    "from slm_weight_editing import drift\n"
    "tiny, diff, corpus = sys.argv[1:4]\n"
    "res = drift.drift(tiny, diff, [corpus], window=16, max_windows=2, device='cpu',\n"
    "                  compute_dtype='checkpoint')\n"
    "print(json.dumps({'dtype': res['dtype'], 'kl_mean': res['variants'][0]['kl_mean']}))\n"
)


def test_sigill_subprocess_is_skipped():
    code = (
        "import os, signal, sys\n"
        "if os.name == 'nt':\n"
        "    import ctypes; ctypes.windll.kernel32.ExitProcess(0xC000001D)\n"
        "import resource; resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
        "os.kill(os.getpid(), signal.SIGILL)\n"
    )
    with pytest.raises(pytest.skip.Exception, match="instruction illégale"):
        run_or_skip_on_sigill([sys.executable, "-c", code])


def test_other_subprocess_failure_is_a_failure_with_stderr():
    cmd = [sys.executable, "-c", "raise RuntimeError('boum-visible')"]
    with pytest.raises(AssertionError, match="boum-visible"):
        run_or_skip_on_sigill(cmd)


def test_subprocess_success_returns_stdout():
    proc = run_or_skip_on_sigill([sys.executable, "-c", "print('ok')"])
    assert proc.stdout.strip() == "ok"


def test_checkpoint_compute_dtype_keeps_bf16(tiny, corpus, tmp_path):
    diff = make_diff(tiny, tmp_path / "d9", {2: 0x3F80})
    # La passe avant bf16 tourne en sous-processus : un SIGILL du runner ne tue pas la suite.
    proc = run_or_skip_on_sigill(
        [sys.executable, "-c", _DRIFT_SCRIPT, str(tiny), str(diff), str(corpus)]
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["dtype"] == "bfloat16" and res["kl_mean"] > 0
    # Rejet avant tout calcul (aucune passe avant) : reste dans le processus pytest.
    with pytest.raises(drift.DriftError, match="--compute-dtype"):
        drift.drift(tiny, diff, [str(corpus)], window=16, device="cpu", compute_dtype="fp8")


def test_contract_drift_output_feeds_verdict(tiny, corpus, tmp_path):
    """Sortie réelle de drift lue par verdict : nom de variante et champs kl_mean/ppl_ratio."""
    from slm_weight_editing.verdict import DRIFT_SCHEMA, _drift_variant

    diff = make_diff(tiny, tmp_path, {5: 0x3F80})
    res = drift.drift(tiny, diff, [str(corpus)], window=16, device="cpu")
    assert res["schema"] == DRIFT_SCHEMA
    var = _drift_variant(json.loads(json.dumps(res)), "bf16")
    assert var is not None and var["kl_mean"] > 0 and var["ppl_ratio"] > 0
