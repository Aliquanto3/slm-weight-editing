"""Dérive hors banc : KL et perplexité de l'édité contre l'original sur un texte neutre.

Mesure faite après le gel, jamais pendant une séance. L'édition est rejouée en mémoire sur
l'original (aucun checkpoint écrit). Variantes : `bf16` (poids édités tels quels) et `q8_0`
(tenseurs touchés passés par Q8_0 puis redéquantifiés ; les autres restent en bf16).
Forward forcé sous `torch.inference_mode()`. Calcul en float32 par défaut (montée exacte des
poids bf16, Q8_0 redéquantifié sans arrondi) ; `--compute-dtype checkpoint` garde le dtype du
checkpoint (la variante q8_0 y est alors arrondie à ce dtype).
Contrat de sortie : `slm-weight-editing/drift-v1` (ni texte du corpus, ni chemin absolu).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCHEMA = "slm-weight-editing/drift-v1"
VARIANTS = ("bf16", "q8_0")
DEFAULT_WINDOW = 512
DEFAULT_MAX_WINDOWS = 200
_TORCH_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}
COMPUTE_DTYPES = ("float32", "checkpoint")


class DriftError(ValueError):
    """Entrée invalide ou mesure impossible (code 2 en ligne de commande)."""


def parse_variants(text: str) -> list[str]:
    names = [v.strip() for v in text.split(",") if v.strip()]
    bad = [v for v in names if v not in VARIANTS]
    if not names or bad or len(set(names)) != len(names):
        raise DriftError(
            f"--variants {text!r} refusé : une ou deux valeurs distinctes parmi "
            + ", ".join(VARIANTS)
        )
    return names


def read_corpus(paths: list[str]) -> tuple[str, bytes, str]:
    """(nom public, octets concaténés, texte) ; noms de fichiers seulement."""
    if not paths:
        raise DriftError("--corpus requis (au moins un fichier texte UTF-8)")
    raw = b""
    for p in paths:
        try:
            raw += Path(p).read_bytes()
        except OSError as exc:
            raise DriftError(f"corpus illisible : {Path(p).name} ({exc.strerror})") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DriftError("corpus : UTF-8 attendu") from exc
    return "+".join(Path(p).name for p in paths), raw, text


def _warn_not_heldout(paths: list[str]) -> None:
    for p in paths:
        if "heldout" not in Path(p).resolve().parts:
            print(
                f"Attention : {Path(p).name} n'est pas sous heldout/ ; le corpus de dérive est "
                "une donnée d'évaluation, à garder hors dépôt et hors de la portée de l'éditeur",
                file=sys.stderr,
            )


def _edited_tensors(
    meta: dict, values: bytes, base: dict, variants: list[str]
) -> tuple[dict, dict]:
    """Octets édités par tenseur touché (bf16) et leur version Q8_0 redéquantifiée (float32)."""
    from slm_weight_editing.freeze import replay_tensors
    from slm_weight_editing.q8_0 import dequantize_q8_0
    from slm_weight_editing.report_gguf import quantize_tensor

    edited, q8 = {}, {}
    for entry, before, after in replay_tensors(meta, values, base):
        name = entry["name"]
        if entry.get("added"):
            raise DriftError(
                f"{name} : diff avec lm_head détaché non pris en charge par drift "
                "(le modèle original n'a pas ce tenseur)"
            )
        if entry["dtype"] not in _TORCH_DTYPES:
            raise DriftError(f"{name} : dtype {entry['dtype']} non pris en charge")
        if before == after:
            continue
        edited[name] = (entry["dtype"], tuple(entry["shape"]), before, after)
        if "q8_0" in variants:
            if entry["dtype"] != "BF16":
                raise DriftError(f"{name} : variante q8_0 limitée aux tenseurs BF16")
            if entry["numel"] % 32:
                raise DriftError(f"{name} : taille non multiple de 32, Q8_0 impossible")
            raw = quantize_tensor(SimpleNamespace(read_bytes=lambda a=after: a), "f32")  # type: ignore[arg-type]
            q8[name] = dequantize_q8_0(raw)
    return edited, q8


def variant_states(edited: dict, q8: dict, dtypes: dict, device: str) -> dict[str, dict]:
    """Tenseurs touchés de chaque variante, au dtype de calcul de chaque paramètre.

    `orig` et `bf16` : octets du checkpoint montés tels quels (exact de bf16 vers float32) ;
    `q8_0` : valeurs redéquantifiées (float32), arrondies seulement si le calcul est en bf16.
    """
    import torch

    states: dict[str, dict] = {"orig": {}, "bf16": {}, "q8_0": {}}
    for tname, (dtype, shape, before, after) in edited.items():
        src = getattr(torch, _TORCH_DTYPES[dtype])
        for key, data in (("orig", before), ("bf16", after)):
            t = torch.frombuffer(bytearray(data), dtype=src).reshape(shape)
            states[key][tname] = t.to(device=device, dtype=dtypes[tname])
        if tname in q8:
            t = torch.from_numpy(q8[tname]).reshape(shape)
            states["q8_0"][tname] = t.to(device=device, dtype=dtypes[tname])
    return states


def _kl_rows(lp_p, lp_q):
    """KL(P ‖ Q) par position, en float32, à partir de log-softmax."""
    return (lp_p.exp() * (lp_p - lp_q)).sum(-1)


def drift(
    original: str | Path,
    edit_diff: str | Path,
    corpora: list[str],
    *,
    window: int = DEFAULT_WINDOW,
    max_windows: int = DEFAULT_MAX_WINDOWS,
    variants: list[str] | None = None,
    device: str = "auto",
    compute_dtype: str = "float32",
) -> dict:
    from slm_weight_editing.freeze import DiffError, load_diff
    from slm_weight_editing.harness import HarnessError, resolve_device
    from slm_weight_editing.safetensors_file import SafetensorsError, open_checkpoint

    variants = variants or list(VARIANTS)
    if compute_dtype not in COMPUTE_DTYPES:
        raise DriftError(f"--compute-dtype {compute_dtype!r} refusé : float32 ou checkpoint")
    if window < 2 or max_windows < 1:
        raise DriftError("--window doit valoir au moins 2 et --max-windows au moins 1")
    original = Path(original)
    if not original.is_dir():
        raise DriftError(f"original introuvable (dossier attendu) : {original.name}")
    try:
        actual = resolve_device(device)
        meta, values = load_diff(edit_diff)
        base = open_checkpoint(original)
        edited, q8 = _edited_tensors(meta, values, base, variants)
    except (HarnessError, DiffError, SafetensorsError) as exc:
        raise DriftError(str(exc)) from exc

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, raw, text = read_corpus(corpora)
    try:
        tokenizer = AutoTokenizer.from_pretrained(original, local_files_only=True)
    except (OSError, ValueError) as exc:
        raise DriftError(
            f"tokenizer illisible dans {original.name} ({type(exc).__name__})"
        ) from exc
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    n_windows = min(len(ids) // window, max_windows)
    if n_windows < 1:
        raise DriftError(f"corpus trop court : {len(ids)} tokens pour une fenêtre de {window}")

    load_dtype = torch.float32 if compute_dtype == "float32" else "auto"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            original, local_files_only=True, dtype=load_dtype
        )
    except (OSError, ValueError) as exc:
        raise DriftError(f"modèle illisible dans {original.name} ({type(exc).__name__})") from exc
    model.requires_grad_(False)
    model.eval()
    model.to(actual)
    state = model.state_dict()
    for tname, (dtype, shape, _, _) in edited.items():
        if tname not in state:
            raise DriftError(f"{tname} : absent du modèle chargé (noms différents du checkpoint)")
        want = "float32" if compute_dtype == "float32" else _TORCH_DTYPES[dtype]
        if str(state[tname].dtype) != f"torch.{want}" or tuple(state[tname].shape) != shape:
            raise DriftError(f"{tname} : dtype ou forme du modèle différents du checkpoint")

    states = variant_states(edited, q8, {k: state[k].dtype for k in edited}, actual)

    def load_state(key: str) -> None:
        for tname, tensor in states[key].items():
            state[tname].copy_(tensor)

    names = ["orig", *variants]
    stats = {k: {"kl": [], "nll": []} for k in names}
    requant: list = []
    with torch.inference_mode():
        for w in range(n_windows):
            chunk = ids[w * window : (w + 1) * window]
            inp = torch.tensor([chunk], device=actual)
            target = inp[0, 1:]
            lps = {}
            for key in names:
                load_state(key)
                logits = model(inp).logits[0, :-1].float()
                lps[key] = torch.log_softmax(logits, -1)
                nll = -lps[key].gather(1, target[:, None])[:, 0]
                stats[key]["nll"].append(nll.cpu().numpy())
            for key in variants:
                stats[key]["kl"].append(_kl_rows(lps["orig"], lps[key]).cpu().numpy())
            if "bf16" in lps and "q8_0" in lps:
                requant.append(_kl_rows(lps["bf16"], lps["q8_0"]).cpu().numpy())
        load_state("orig")

    ppl = {
        k: float(np.exp(np.concatenate(v["nll"]).astype(np.float64).mean()))
        for k, v in stats.items()
    }
    out_variants = []
    for key in variants:
        kl = np.concatenate(stats[key]["kl"]).astype(np.float64)
        out_variants.append(
            {
                "name": key,
                "kl_mean": float(kl.mean()),
                "kl_p95": float(np.percentile(kl, 95)),
                "ppl_original": ppl["orig"],
                "ppl_edit": ppl[key],
                "ppl_ratio": ppl[key] / ppl["orig"],
            }
        )
    diff_sha = hashlib.sha256(Path(edit_diff).read_bytes()).hexdigest()
    return {
        "schema": SCHEMA,
        "corpus": {
            "name": name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "tokens": n_windows * window,
            "windows": n_windows,
            "window": window,
        },
        "original": original.name,
        "edit": diff_sha,
        "device": actual,
        "dtype": str(next(iter(state.values())).dtype).removeprefix("torch."),  # de calcul
        "variants": out_variants,
        "requant_kl_mean": float(np.concatenate(requant).astype(np.float64).mean())
        if requant
        else None,
    }


def render_markdown(result: dict) -> str:
    c = result["corpus"]
    lines = [
        "# Dérive hors banc",
        "",
        f"- Original : {result['original']} ; édition (sha256 du diff) : `{result['edit']}`",
        f"- Corpus : {c['name']} (sha256 `{c['sha256']}`), {c['windows']} fenêtres de "
        f"{c['window']} tokens ({c['tokens']} tokens, "
        f"{c['windows'] * (c['window'] - 1)} positions scorées)",
        f"- Appareil : {result['device']}, dtype de calcul {result['dtype']}",
        "- KL(original ‖ édité) en nats par token ; perplexité sur les mêmes tokens.",
        "",
        "| Variante | KL moyenne | KL p95 | PPL original | PPL édité | Rapport PPL |",
        "|---|---|---|---|---|---|",
    ]
    for v in result["variants"]:
        lines.append(
            f"| {v['name']} | {v['kl_mean']:.6f} | {v['kl_p95']:.6f} | {v['ppl_original']:.4f} "
            f"| {v['ppl_edit']:.4f} | {v['ppl_ratio']:.5f} |"
        )
    rq = result["requant_kl_mean"]
    lines += [
        "",
        "Requantification, KL(édité bf16 ‖ édité q8_0) : "
        + ("non mesurée" if rq is None else f"{rq:.6f} nats par token"),
        "",
    ]
    return "\n".join(lines)


def write_report(result: dict, out: str | Path) -> tuple[Path, Path]:
    js = Path(out)
    md = js.with_suffix(".md")
    if md == js:
        raise DriftError("--out doit se terminer par .json (le résumé Markdown prend .md)")
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md.write_text(render_markdown(result), encoding="utf-8")
    return md, js


def add_parser(sub) -> None:
    p = sub.add_parser(
        "drift",
        help="dérive hors banc : KL et perplexité de l'édité contre l'original (texte neutre)",
        description=(
            "Rejoue le diff gelé en mémoire, mesure KL(original ‖ édité) et la perplexité sur un "
            "corpus neutre, en bf16 et après Q8_0 des tenseurs touchés. Après le gel seulement."
        ),
    )
    p.add_argument("--original", required=True, help="dossier du checkpoint original")
    p.add_argument("--edit-diff", required=True, help="diff.json d'une séance gelée (ou témoin)")
    p.add_argument("--corpus", action="append", help="fichier texte UTF-8 (répétable)")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="tokens par fenêtre (512)")
    p.add_argument(
        "--max-windows", type=int, default=DEFAULT_MAX_WINDOWS, help="fenêtres au plus (200)"
    )
    p.add_argument("--variants", default="bf16,q8_0", help="bf16, q8_0 ou bf16,q8_0 (défaut)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--compute-dtype",
        choices=COMPUTE_DTYPES,
        default="float32",
        help="float32 (défaut, Q8_0 sans arrondi ; mémoire doublée) ou dtype du checkpoint",
    )
    p.add_argument("--out", help="JSON de sortie (défaut models/derive/<sha256 du diff>.json)")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    try:
        variants = parse_variants(args.variants)
        corpora = args.corpus or []
        result = drift(
            args.original,
            args.edit_diff,
            corpora,
            window=args.window,
            max_windows=args.max_windows,
            variants=variants,
            device=args.device,
            compute_dtype=args.compute_dtype,
        )
        out = args.out or f"models/derive/{result['edit'][:12]}.json"
        _warn_not_heldout(corpora)
        md_path, js_path = write_report(result, out)
    except (DriftError, OSError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2
    print(f"Résumé : {md_path}")
    print(f"Chiffres : {js_path}")
    return 0
