"""Témoin « édition aléatoire de même taille » d'un diff gelé (story 3.1, piste 1 de la veille).

À partir d'un diff gelé et de l'original, écrit un diff témoin au même format (rejouable par
`apply-diff`, accepté par `report-gguf --edit-diff`) dont, tenseur par tenseur, le delta est
aléatoire mais de même norme L2 que le delta de l'édition (calcul en float64) :

- `same-support` (défaut) : mêmes indices que le diff source, delta gaussien remis à la norme ;
- `rank1` : delta de rang 1 `norme * u vᵀ` sur le bloc (lignes x colonnes) qui englobe les
  indices touchés d'un tenseur 2-D, u et v unitaires aléatoires ; refusé si ce bloc dépasse le
  plafond `max_changed_share` du diff source (10 % au gel).

Les valeurs nouvelles sont castées dans le dtype du tenseur (arrondi au plus proche, pair en cas
d'égalité pour bf16). Un élément dont l'arrondi laisse les octets inchangés sort du diff : leur
nombre (`rounded_away`) et la norme réellement obtenue sont publiés dans le champ `control`.

Champs de séance du diff témoin (aucun journal inventé) : `session_id` = `random-control-<mode>-
seed<N>`, `base_revision` recopié du diff source, `budget` nul, `batches_used` 0, `journal` sans
fichier ni sha256, `files_changed` vide, `frozen_at` nul. Écriture atomique, graine requise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from slm_weight_editing.compare_edits import bytes_to_f64
from slm_weight_editing.freeze import (
    DIFF_FILE,
    FORMAT,
    MAX_CHANGED_SHARE,
    VALUES_FILE,
    DiffError,
    _entry_arrays,
    _pack_values,
    _uint,
    _write_atomic,
    load_diff,
)
from slm_weight_editing.harness import HarnessError
from slm_weight_editing.safetensors_file import SafetensorsError, open_checkpoint

MODES = ("same-support", "rank1")
_FLOAT = {"BF16": None, "F16": "<f2", "F32": "<f4", "F64": "<f8"}


class ControlError(HarnessError):
    """Témoin refusé (code 2)."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def to_dtype_bits(values: np.ndarray, dtype: str) -> np.ndarray:
    """float64 -> motifs binaires (uint) du dtype, arrondi au plus proche (pair si égalité)."""
    if dtype == "BF16":
        u32 = values.astype("<f4").view("<u4")
        rounded = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        return (rounded >> np.uint32(16)).astype("<u2")
    return values.astype(_FLOAT[dtype]).view(_uint(dtype, "témoin"))


def _unit(rng: np.random.Generator, n: int) -> np.ndarray:
    vec = rng.standard_normal(n)
    norm = float(np.linalg.norm(vec))
    while norm == 0.0:  # n = 1 ou tirage nul : improbable, mais jamais de division par zéro
        vec = rng.standard_normal(n)
        norm = float(np.linalg.norm(vec))
    return vec / norm


def _control_delta(
    mode: str,
    entry: dict,
    idx: np.ndarray,
    target: float,
    rng: np.random.Generator,
    cap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(indices plats, delta float64) du témoin pour un tenseur.

    En rank1, le bloc englobant est refusé avant d'être construit s'il dépasse le plafond `cap`
    (part des éléments du tenseur) du diff source : deux indices aux coins d'une matrice
    donneraient sinon un témoin dense, que le gel aurait refusé.
    """
    if mode == "same-support":
        return idx, _unit(rng, len(idx)) * target
    shape = entry["shape"]
    if len(shape) != 2:
        raise ControlError(
            f"{entry['name']} : mode rank1 demande un tenseur 2-D, forme {shape} refusée"
        )
    rows, cols = idx // shape[1], idx % shape[1]
    r0, r1, c0, c1 = int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())
    size = (r1 - r0 + 1) * (c1 - c0 + 1)
    if size > cap * entry["numel"]:
        raise ControlError(
            f"{entry['name']} : bloc de rang 1 de {size}/{entry['numel']} éléments "
            f"({size / entry['numel']:.1%}), plafond {cap:.0%} du diff source : témoin refusé"
        )
    u, v = _unit(rng, r1 - r0 + 1), _unit(rng, c1 - c0 + 1)
    block = target * np.outer(u, v)
    flat = (np.arange(r0, r1 + 1)[:, None] * shape[1] + np.arange(c0, c1 + 1)[None, :]).ravel()
    return flat.astype(np.int64), block.ravel()


def build_control(
    diff_path: str | Path, original: str | Path, *, seed: int, mode: str = "same-support"
) -> tuple[dict, bytes]:
    """Diff témoin (contenu de diff.json, octets de diff.bin) ; ne touche pas au disque."""
    if mode not in MODES:
        raise ControlError(f"mode {mode!r} inconnu ({', '.join(MODES)})")
    if type(seed) is not int or seed < 0:
        raise ControlError(f"graine {seed!r} refusée : entier positif ou nul attendu")
    diff_path = Path(diff_path)
    meta, values = load_diff(diff_path)
    if meta.get("detached_lm_head") is not None or any(e.get("added") for e in meta["tensors"]):
        raise ControlError("diff avec lm_head détaché (tenseur ajouté) : témoin non géré, refusé")
    original = Path(original)
    if not original.is_dir():
        raise ControlError(f"original introuvable : {original.name}")
    base = open_checkpoint(original)
    cap = meta.get("max_changed_share")
    if not isinstance(cap, int | float) or isinstance(cap, bool) or not 0 < cap <= 1:
        cap = MAX_CHANGED_SHARE
    rng = np.random.default_rng(seed)
    parts, controls = [], []
    for entry in sorted(meta["tensors"], key=lambda e: e["name"]):
        name, dtype, shape = entry["name"], entry["dtype"], tuple(entry["shape"])
        st = base.get(name)
        if st is None or tuple(st.shape) != shape or st.dtype != dtype:
            raise ControlError(f"{name} : absent de l'original ou forme et dtype différents")
        if dtype not in _FLOAT:
            raise ControlError(f"{name} : dtype {dtype} non géré par le témoin")
        before = st.read_bytes()
        if _sha(before) != entry["sha256_before"]:
            raise ControlError(
                f"{name} : l'original n'a pas le sha256 avant du diff ; témoin refusé"
            )
        idx, vals = _entry_arrays(entry, values)
        if len(idx) == 0:
            continue
        u = _uint(dtype, name)
        before_f64 = bytes_to_f64(before, dtype, shape, name).ravel()
        after_arr = np.frombuffer(before, u).copy()
        after_arr[idx] = vals
        after_f64 = bytes_to_f64(after_arr.tobytes(), dtype, shape, name).ravel()
        target = float(np.linalg.norm(after_f64[idx] - before_f64[idx]))
        cidx, delta = _control_delta(mode, entry, idx, target, rng, cap)
        bits = to_dtype_bits(before_f64[cidx] + delta, dtype)
        base_bits = np.frombuffer(before, u)
        keep = bits != base_bits[cidx]
        cidx, bits = cidx[keep], bits[keep]
        new_arr = base_bits.copy()
        new_arr[cidx] = bits
        new_f64 = bytes_to_f64(new_arr.tobytes(), dtype, shape, name).ravel()
        if not np.all(np.isfinite(new_f64[cidx])):
            raise ControlError(f"{name} : valeur non finie après arrondi ; témoin refusé")
        obtained = float(np.linalg.norm(new_f64[cidx] - before_f64[cidx]))
        new_entry = {
            "name": name,
            "shape": list(shape),
            "dtype": dtype,
            "numel": entry["numel"],
            "changed": int(len(cidx)),
            "sha256_before": entry["sha256_before"],
            "sha256_after": _sha(new_arr.tobytes()),
        }
        parts.append((new_entry, cidx, bits))
        controls.append(
            {
                "name": name,
                "target_norm": target,
                "obtained_norm": obtained,
                "source_changed": int(len(idx)),
                "rounded_away": int(np.count_nonzero(~keep)),
            }
        )
    entries, packed = _pack_values(parts)
    control = {
        "kind": "random",
        "mode": mode,
        "seed": seed,
        "source_diff_sha256": _sha(diff_path.read_bytes()),
        "tensors": controls,
    }
    out = {
        "format": FORMAT,
        "session_id": f"random-control-{mode}-seed{seed}",
        "base_revision": meta.get("base_revision"),
        "budget": None,
        "batches_used": 0,
        "journal": {"file": None, "sha256": None},
        "max_changed_share": meta.get("max_changed_share"),
        "values_file": {"name": VALUES_FILE, "sha256": _sha(packed), "bytes": len(packed)},
        "detached_lm_head": None,
        "tensors": entries,
        "files_changed": [],
        "frozen_at": None,
        "control": control,
    }
    return out, packed


def write_control(diff: dict, packed: bytes, out: str | Path) -> Path:
    """Écrit diff.bin puis diff.json dans `out` (vide ou absent) ; renvoie diff.json."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ControlError(f"sortie non vide : {out.name}")
    out.mkdir(parents=True, exist_ok=True)
    _write_atomic(out / VALUES_FILE, packed)
    text = (json.dumps(diff, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _write_atomic(out / DIFF_FILE, text)
    return out / DIFF_FILE


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "random-control",
        help="écrit un diff témoin aléatoire de même norme que le diff gelé",
        description=(
            "Témoin de l'édition : mêmes indices (same-support) ou direction de rang 1 (rank1), "
            "valeurs aléatoires, même norme L2 du delta par tenseur. Rejouable par apply-diff."
        ),
    )
    p.add_argument("--diff", required=True, help="diff.json gelé (edit-diff-v1 ou v2)")
    p.add_argument("--original", required=True, help="checkpoint original (dossier)")
    p.add_argument("--seed", required=True, type=int, help="graine (entier)")
    p.add_argument("--mode", choices=MODES, default="same-support")
    p.add_argument("--out", required=True, help="dossier de sortie (vide ou absent)")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    try:
        diff, packed = build_control(args.diff, args.original, seed=args.seed, mode=args.mode)
        path = write_control(diff, packed, args.out)
    except (HarnessError, DiffError, SafetensorsError, OSError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return getattr(exc, "exit_code", 1)
    for t in diff["control"]["tensors"]:
        print(
            f"{t['name']} : norme visée {t['target_norm']:.6g}, obtenue {t['obtained_norm']:.6g}, "
            f"{t['rounded_away']} éléments sortis du diff par l'arrondi"
        )
    print(f"Diff témoin : {path}")
    return 0
