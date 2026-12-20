"""drift : KL et perplexité sur un modèle minuscule généré dans le test (CPU, hors ligne)."""

from __future__ import annotations

import hashlib
import json
import shutil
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
    assert data["original"] == "orig" and data["device"] == "cpu" and data["dtype"] == "bfloat16"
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


def test_cuda_without_gpu_is_refused_and_writes_nothing(tiny, corpus, tmp_path, capsys):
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
