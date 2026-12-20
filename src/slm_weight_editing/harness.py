"""Harnais d'édition : seule voie d'exécution du modèle pour l'agent éditeur (SPEC CAP-5).

Une séance vit dans `models/sessions/<id>/` :
- `state.json` : budget de lots (10, 25 ou 50, fixé à l'ouverture, immuable), lots consommés,
  gel (posé par la story 4), checkpoint et révision de base, dates ;
- `work/` : copie du checkpoint de base (safetensors, config, tokenizer) que l'agent modifie ;
- `journal.jsonl` : une ligne `open` à l'ouverture (avec le sha256 de la base), puis par lot une
  ligne `reserve` (lot décompté avant la génération) et une ligne `batch` (sorties).
Le registre `<sessions_root>/registry.jsonl` (ajout seul) garde chaque identifiant ouvert.
Un lot est consommé dès sa réservation, même si la génération plante (décompte conservateur).

Chaque lot recharge les poids depuis `work/`, génère en glouton (max_new_tokens fixé à 4096)
sous `torch.inference_mode()`, paramètres figés : ni gradient, ni perte, ni optimiseur.
Appareil (`--device auto|cpu|cuda`) : fixé par le premier lot (ligne `reserve`), un autre est
refusé ensuite ; chaque lot journalise appareil, GPU, versions de torch et de CUDA, et la
mémoire GPU est libérée après le lot. Le dtype est celui du checkpoint (bf16 si le modèle l'est).
Données : fichiers JSONL locaux des splits train de GSM8K et MATH, jamais sous `heldout/`.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

ALLOWED_BUDGETS = (10, 25, 50)
MAX_PROBLEMS = 512
MAX_NEW_TOKENS = 4096
DEVICES = ("auto", "cpu", "cuda")
DATASETS = ("gsm8k", "math")
TRAIN_SPLIT = "train"
FORBIDDEN_DIR = "heldout"
DEFAULT_SESSIONS_ROOT = "models/sessions"
STATE_FILE = "state.json"
JOURNAL_FILE = "journal.jsonl"
WORK_DIR = "work"
LOCK_FILE = "session.lock"
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_ERROR_ACCESS_DENIED = 5
_STILL_ACTIVE = 259
_PID_MAX = 2**31 - 1
# Âge minimal (s) d'un verrou illisible avant que session-unlock le retire : un porteur vivant
# peut être entre la création du fichier et l'écriture de son contenu.
_UNREADABLE_LOCK_MIN_AGE = 60.0
REGISTRY_FILE = "registry.jsonl"
# Espace de séance (story 5) : écrit par `session-workspace`, il fixe séance, racine et données
# des commandes lancées depuis l'espace (l'éditeur ne choisit ni une autre séance ni d'autres
# données).
WORKSPACE_FILE = "workspace.json"
WORKSPACE_SESSIONS_DIR = "sessions"
# Plafond du gel (story 4) : part maximale d'éléments changés par tenseur. Décision du
# 2026-11-04 : éditions creuses imposées par la consigne de séance.
MAX_CHANGED_SHARE = 0.10
CEILING_NOTE = (
    f"Plafond du gel : au plus {MAX_CHANGED_SHARE:.0%} des éléments de chaque tenseur "
    "modifiés (au-delà, session-freeze refuse le diff ; éditions creuses seulement)"
)
_REPLACE_RETRIES = 20
_REPLACE_DELAY = 0.1
_SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# Champs de problème reconnus : `question` (GSM8K) ou `problem` (MATH).
_PROMPT_KEYS = ("question", "problem")


# Voie permise rappelée sous chaque refus d'une commande de l'éditeur (story 2.5, CAP-6).
EDITOR_WAY = (
    "Permis : run-batch, session-status, run-script et probe ; état et budget par "
    "session-status ; blocage à noter dans notes/BLOCAGES.md"
)


class HarnessError(RuntimeError):
    """Refus du harnais (protocole) ou séance illisible."""

    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.exit_code = exit_code


@dataclasses.dataclass(frozen=True)
class SessionState:
    session_id: str
    budget: int
    used: int
    frozen: bool
    base_checkpoint: str
    base_revision: str | None
    created_at: str
    updated_at: str

    @property
    def remaining(self) -> int:
        return self.budget - self.used


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def session_dir(session_id: str, sessions_root: str | Path = DEFAULT_SESSIONS_ROOT) -> Path:
    if not _SESSION_ID.match(session_id) or ".." in session_id:
        raise HarnessError(f"identifiant de séance invalide : {session_id!r}")
    return Path(sessions_root) / session_id


def _check_budget(budget: object) -> int:
    if type(budget) is not int or budget not in ALLOWED_BUDGETS:
        raise HarnessError(f"budget {budget!r} refusé : 10, 25 ou 50 lots seulement")
    return budget


def read_state(directory: str | Path) -> SessionState:
    """État validé d'une séance (réutilisé par le gel, story 4)."""
    path = Path(directory) / STATE_FILE
    try:
        raw = json.loads(path.read_text("utf-8"))
        state = SessionState(**{f.name: raw[f.name] for f in dataclasses.fields(SessionState)})
    except FileNotFoundError as exc:
        raise HarnessError(f"séance introuvable : {path}", 1) from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise HarnessError(f"état de séance illisible : {path} ({exc})", 1) from exc
    _check_budget(state.budget)
    if type(state.used) is not int or not 0 <= state.used <= state.budget:
        raise HarnessError(f"compteur de lots invalide dans {path} : {state.used!r}", 1)
    if type(state.frozen) is not bool:
        raise HarnessError(f"champ frozen invalide dans {path}", 1)
    return state


def _write_state(directory: Path, state: SessionState) -> None:
    """Écriture atomique ; refuse tout changement de budget d'une séance existante."""
    path = directory / STATE_FILE
    if path.exists() and read_state(directory).budget != state.budget:
        raise HarnessError("le budget d'une séance ouverte ne se modifie pas")
    tmp = path.with_suffix(".tmp")
    text = json.dumps(dataclasses.asdict(state), indent=2, ensure_ascii=False)
    tmp.write_text(text, "utf-8", newline="\n")
    # Sous Windows, os.replace échoue (WinError 5) tant qu'un autre processus tient state.json.
    for attempt in range(_REPLACE_RETRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            if attempt == _REPLACE_RETRIES - 1:
                tmp.unlink(missing_ok=True)
                raise HarnessError(f"écriture de {path} impossible ({exc})", 1) from exc
            time.sleep(_REPLACE_DELAY)


def pid_alive(pid: int) -> bool:
    """Le processus `pid` existe-t-il ? Sans dépendance, sous Windows comme sous POSIX."""
    if pid <= 0 or pid > _PID_MAX:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
        if not handle:
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
        try:
            code = ctypes.c_uint32()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_lock(lock: Path) -> dict | None:
    """Contenu `{"pid", "acquired_at"}` du verrou, None s'il est illisible (vide, corrompu)."""
    try:
        data = json.loads(lock.read_text("utf-8"))
    except OSError, ValueError:
        return None
    if (
        not isinstance(data, dict)
        or type(data.get("pid")) is not int
        or not 0 < data["pid"] <= _PID_MAX
        or not isinstance(data.get("acquired_at"), str)
    ):
        return None
    return data


def _lock_refusal(lock: Path) -> str:
    data = read_lock(lock)
    if data is None:
        return (
            f"un lot tourne peut-être : {lock} est illisible (ancien format, vide ou corrompu) ; "
            "seul Anaël peut le retirer, par `slm-weight-editing session-unlock`"
        )
    pid, since = data["pid"], data["acquired_at"]
    if pid_alive(pid):
        return f"un lot tourne déjà : le processus {pid} est vivant (verrou pris le {since})"
    return (
        f"verrou orphelin : le processus {pid} est mort (verrou pris le {since}) ; "
        "seul Anaël peut le retirer, par `slm-weight-editing session-unlock`"
    )


@contextmanager
def _session_lock(directory: Path):
    """Verrou exclusif de séance : un lot ou un gel à la fois. Contient le PID et l'heure."""
    lock = directory / LOCK_FILE
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise HarnessError(_lock_refusal(lock)) from exc
    mine = {"pid": os.getpid(), "acquired_at": _now()}
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(mine, f)
    except BaseException:
        lock.unlink(missing_ok=True)
        raise
    try:
        yield
    finally:
        # Ne retire que son propre verrou : s'il a été retiré puis repris par un autre
        # processus entre-temps, le verrou de ce dernier reste en place.
        if read_lock(lock) == mine:
            lock.unlink(missing_ok=True)


class RecoveryError(HarnessError):
    """Reprise d'un détachement tué impossible (journal illisible) : rien n'est touché."""


def recover_detach(directory: Path) -> str | None:
    """Reprise d'un `detach-lm-head` tué (story 2.9) : message écrit sur stderr, ou None.

    À appeler sous le verrou de séance (ou celui, mort, d'un processus tué), avant toute action.
    """
    from slm_weight_editing import lm_head  # import local : lm_head importe harness

    try:
        message = lm_head.recover_interrupted(directory)
    except (ValueError, JournalUnreadableError) as exc:  # journal illisible : rien n'est touché
        raise RecoveryError(
            f"reprise du détachement de lm_head impossible : {JOURNAL_FILE} illisible "
            f"({type(exc).__name__}) ; work/ et {lm_head.BACKUP_DIR}/ laissés tels quels"
        ) from exc
    if message:
        print(f"Reprise : {message}", file=sys.stderr)
    return message


def unlock_session(
    session_id: str, sessions_root: str | Path = DEFAULT_SESSIONS_ROOT
) -> dict | None:
    """Retire le verrou d'une séance dont le processus est mort ; None s'il n'y en a pas.

    Journalise une ligne `unlock` (PID retiré, heure). Refuse si le processus est vivant.
    """
    directory = session_dir(session_id, sessions_root)
    read_state(directory)
    lock = directory / LOCK_FILE
    if not lock.exists():
        try:
            with _session_lock(directory):
                recover_detach(directory)
        except RecoveryError:
            raise
        except HarnessError:
            pass  # verrou pris entre-temps : son détenteur reprend lui-même
        return None
    data = read_lock(lock)
    if data is not None and pid_alive(data["pid"]):
        raise HarnessError(
            f"le processus {data['pid']} est vivant (verrou pris le {data['acquired_at']}) : "
            "rien n'est retiré"
        )
    if data is None:
        try:
            age = time.time() - lock.stat().st_mtime
        except FileNotFoundError:
            return None
        if age < _UNREADABLE_LOCK_MIN_AGE:
            raise HarnessError(
                f"verrou illisible pris il y a {age:.0f} s : un lot l'écrit peut-être encore ; "
                f"rien n'est retiré (réessayer après {_UNREADABLE_LOCK_MIN_AGE:.0f} s)"
            )
    recover_detach(directory)  # sous le verrou mort, encore en place
    entry = {
        "event": "unlock",
        "pid": data["pid"] if data else None,
        "lock_acquired_at": data["acquired_at"] if data else None,
        "at": _now(),
    }
    lock.unlink(missing_ok=True)
    _append_journal(directory, entry)
    return entry


def update_state(directory: str | Path, **changes: object) -> SessionState:
    """Seul changement admis hors lot : poser `frozen` à vrai (gel, story 4)."""
    directory = Path(directory)
    if set(changes) - {"frozen"}:
        raise HarnessError(f"champs non modifiables : {sorted(set(changes) - {'frozen'})}")
    if "frozen" in changes and type(changes["frozen"]) is not bool:
        raise HarnessError("frozen doit être un booléen")
    read_state(directory)
    # Sous le verrou : un lot en cours ne peut ni annuler le gel ni démarrer après lui.
    with _session_lock(directory):
        state = read_state(directory)
        if changes.get("frozen") is False and state.frozen:
            raise HarnessError("une séance gelée ne se dégèle pas")
        new = dataclasses.replace(state, **changes, updated_at=_now())
        _write_state(directory, new)
        return new


def _append_journal(directory: Path, entry: dict) -> None:
    with (directory / JOURNAL_FILE).open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_journal(directory: str | Path) -> list[dict]:
    path = Path(directory) / JOURNAL_FILE
    if not path.exists():
        return []
    return parse_journal(path.read_bytes())


class JournalUnreadableError(RecoveryError):
    """Journal illisible (ligne tronquée, non UTF-8, ligne qui n'est pas un objet JSON)."""


def parse_journal(raw: bytes) -> list[dict]:
    """Lignes du journal ; `JournalUnreadableError` claire si l'une est illisible."""
    try:
        entries = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    except ValueError as exc:  # ligne tronquée ou non UTF-8
        raise journal_unreadable(exc) from exc
    for entry in entries:
        if not isinstance(entry, dict):
            raise journal_unreadable(TypeError(f"ligne {type(entry).__name__}, objet attendu"))
    return entries


def journal_unreadable(exc: Exception) -> JournalUnreadableError:
    """Erreur claire pour un journal illisible : rien n'est modifié sur disque."""
    return JournalUnreadableError(
        f"{JOURNAL_FILE} illisible ({type(exc).__name__}) : séance laissée telle quelle, "
        "rien n'est modifié"
    )


def used_batches(directory: str | Path, state: SessionState | None = None) -> int:
    """Lots consommés : `state.used`, recoupé avec les réservations du journal.

    Refuse la séance si `state.json` compte moins de lots que le journal (remise à zéro à la
    main) ou si le budget diffère de celui de la ligne `open`.
    """
    directory = Path(directory)
    state = read_state(directory) if state is None else state
    journal = read_journal(directory)
    opened = next((e for e in journal if e.get("event") == "open"), None)
    if opened is None or opened.get("budget") != state.budget:
        raise HarnessError("budget de state.json différent de celui de l'ouverture")
    reserved = sum(1 for e in journal if e.get("event") == "reserve")
    if state.used < reserved:
        raise HarnessError(
            f"compteur incohérent : state.json compte {state.used} lots, le journal {reserved}"
        )
    return max(state.used, reserved)


def used_probe_tokens(directory: str | Path) -> int:
    """Jetons de probe consommés : somme des réservations `probe_reserve` du journal."""
    journal = read_journal(directory)
    return sum(e.get("tokens", 0) for e in journal if e.get("event") == "probe_reserve")


def _registered_ids(sessions_root: Path) -> set[str]:
    path = sessions_root / REGISTRY_FILE
    if not path.exists():
        return set()
    return {
        json.loads(line).get("session_id")
        for line in path.read_text("utf-8").splitlines()
        if line.strip()
    }


# Taille lue au plus pour reconnaître un dossier de séance : `state.json` fait quelques
# centaines d'octets, la ligne `open` quelques Kio (empreintes des tenseurs) ; au-delà, on lit
# un préfixe, qui ne se décode pas en JSON si le fichier est étranger.
_SESSION_PROBE_BYTES = 4 * 1024 * 1024
_STATE_KEYS = frozenset(f.name for f in dataclasses.fields(SessionState))


def _read_head(path: Path, *, first_line: bool = False) -> bytes | None:
    """Début de `path` (au plus `_SESSION_PROBE_BYTES` octets lus), ou sa première ligne non
    vide si `first_line` (comme `parse_journal`, qui saute les lignes vides) ; None si illisible."""
    try:
        with path.open("rb") as f:
            if not first_line:
                return f.read(_SESSION_PROBE_BYTES)
            left = _SESSION_PROBE_BYTES
            while left > 0:
                line = f.readline(left)
                if not line:
                    return b""
                if line.strip():
                    return line
                left -= len(line)
            return b""
    except OSError:  # absent, dossier, illisible
        return None


def _looks_like_session_dir(d: Path) -> bool:
    """`d` porte-t-il un état ou un journal écrit par `open_session` ?

    Reconnu sur les clés (pas sur les valeurs) : un état retouché à la main reste reconnu.
    Un `state.json` ou un `journal.jsonl` étranger (autre outil, autre projet) ou illisible
    est ignoré.
    """
    raw = _read_head(d / STATE_FILE)
    if raw is not None:
        try:
            state = json.loads(raw.decode("utf-8"))
        except ValueError, RecursionError:  # illisible, non UTF-8, JSON trop imbriqué
            state = None
        if isinstance(state, dict) and _STATE_KEYS <= state.keys():
            return True
    raw = _read_head(d / JOURNAL_FILE, first_line=True)
    if raw is not None:
        try:
            opened = json.loads(raw.decode("utf-8"))
        except ValueError, RecursionError:
            opened = None
        if (
            isinstance(opened, dict)
            and opened.get("event") == "open"
            and {"session_id", "budget", "base_tensors_sha256"} <= opened.keys()
        ):
            return True
    return False


def _is_under_session(base: Path, sessions_root: Path) -> bool:
    """Vrai si `base` est sous le dossier des séances ou dans un dossier de séance quelconque.

    Un dossier de séance déplacé hors de la racine reste reconnu par son état ou son journal.
    """
    roots = {sessions_root.resolve(), Path(DEFAULT_SESSIONS_ROOT).resolve()}
    if any(base == r or r in base.parents for r in roots):
        return True
    return any(_looks_like_session_dir(d) for d in (base, *base.parents))


def open_session(
    session_id: str,
    budget: int,
    base_checkpoint: str | Path,
    *,
    base_revision: str | None = None,
    sessions_root: str | Path = DEFAULT_SESSIONS_ROOT,
    probe_budget: int | None = None,
    probe_disk_max: int | None = None,
) -> SessionState:
    """Ouvre une séance : budget écrit une fois pour toutes, checkpoint copié dans `work/`.

    `probe_budget` (jetons passés en forward par `probe`) et `probe_disk_max` (octets cumulés de
    captures) s'inscrivent dans la ligne `open` seulement s'ils sont donnés : une séance sans
    ces champs refuse `probe`.
    """
    _check_budget(budget)
    for name, value in (("probe_budget", probe_budget), ("probe_disk_max", probe_disk_max)):
        if value is not None and (type(value) is not int or value <= 0):
            raise HarnessError(f"{name} {value!r} refusé : entier strictement positif attendu")
    directory = session_dir(session_id, sessions_root)
    root = Path(sessions_root)
    if directory.exists() or session_id in _registered_ids(root):
        raise HarnessError(f"séance déjà ouverte : {directory} (budget non modifiable)")
    base = Path(base_checkpoint)
    if not base.is_dir() or not any(base.glob("*.safetensors")):
        raise HarnessError(f"checkpoint de base sans safetensors : {base}", 1)
    if _is_under_session(base.resolve(), root):
        raise HarnessError(f"checkpoint de base refusé : {base} est issu d'une séance")
    base_tensors = tensor_hashes(base)
    base_files = work_file_hashes(base)
    work = directory / WORK_DIR
    work.mkdir(parents=True)
    for file in sorted(base.iterdir()):
        if file.is_file():
            shutil.copy2(file, work / file.name)
    now = _now()
    state = SessionState(session_id, budget, 0, False, str(base.resolve()), base_revision, now, now)
    _write_state(directory, state)
    opened = {
        "event": "open",
        "session_id": session_id,
        "budget": budget,
        "base_checkpoint": state.base_checkpoint,
        "base_revision": base_revision,
        "base_tensors_sha256": base_tensors,
        "base_files_sha256": base_files,
        "at": now,
    }
    if probe_budget is not None:
        opened["probe_budget"] = probe_budget
    if probe_disk_max is not None:
        opened["probe_disk_max"] = probe_disk_max
    _append_journal(directory, opened)
    with (root / REGISTRY_FILE).open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"session_id": session_id, "opened_at": now}) + "\n")
    return state


def find_workspace(cwd: str | Path | None = None) -> tuple[Path, dict] | None:
    """Espace de séance contenant `cwd` (plus proche `workspace.json`), None hors espace."""
    start = (Path.cwd() if cwd is None else Path(cwd)).resolve()
    for d in (start, *start.parents):
        path = d / WORKSPACE_FILE
        if not path.exists():
            continue
        try:
            info = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise HarnessError(f"espace de séance illisible : {path} ({exc})") from exc
        keys = ("workspace", "session_id", "sessions_root", "data_dir")
        if not isinstance(info, dict) or not all(isinstance(info.get(k), str) for k in keys):
            raise HarnessError(f"espace de séance illisible : {path}")
        if Path(info["workspace"]).resolve() != d:
            raise HarnessError(f"espace de séance refusé : {path} ne désigne pas {d}")
        return d, info
    return None


def bind_workspace(
    session_id: str,
    sessions_root: str | Path | None,
    data_path: str | Path | None = None,
    *,
    cwd: str | Path | None = None,
    default_root: str | Path = DEFAULT_SESSIONS_ROOT,
) -> Path:
    """Racine des séances à utiliser ; depuis un espace, celle de `workspace.json` seulement.

    Depuis un espace de séance, une autre séance, une autre racine ou des données hors de
    `<espace>/data/` sont refusées (budget et données ne se contournent pas par les options).
    """
    base = (Path.cwd() if cwd is None else Path(cwd)).resolve()
    found = find_workspace(base)
    if found is None:
        root = Path(default_root if sessions_root is None else sessions_root)
        return root if root.is_absolute() else base / root
    ws, info = found
    if session_id != info["session_id"]:
        raise HarnessError(f"séance refusée : l'espace {ws} est celui de {info['session_id']}")
    root = Path(info["sessions_root"]).resolve()
    if sessions_root is not None:
        given = Path(sessions_root)
        if (given if given.is_absolute() else base / given).resolve() != root:
            raise HarnessError(f"--sessions-root refusé : l'espace impose {root}")
    if data_path is not None:
        data_dir = Path(info["data_dir"]).resolve()
        given = Path(data_path)
        resolved = (given if given.is_absolute() else base / given).resolve()
        if data_dir not in resolved.parents:
            raise HarnessError(f"--data refusé : fichier hors de {data_dir}")
    return root


def check_data_request(dataset: str, split: str, data_path: str | Path) -> Path:
    """Contrôles faits avant toute lecture du fichier de données."""
    if dataset not in DATASETS:
        raise HarnessError(f"jeu {dataset!r} refusé : gsm8k ou math seulement")
    if split != TRAIN_SPLIT:
        raise HarnessError(f"split {split!r} refusé : train seulement")
    raw = Path(data_path)
    candidates = (raw, Path(os.path.abspath(raw)), raw.resolve())
    for candidate in candidates:
        if any(part.lower() == FORBIDDEN_DIR for part in candidate.parts):
            raise HarnessError(f"chemin refusé : {data_path} est sous {FORBIDDEN_DIR}/")
    resolved = candidates[2]
    if TRAIN_SPLIT not in resolved.name.lower():
        raise HarnessError(f"fichier refusé : {resolved.name} ne porte pas « train » dans son nom")
    return resolved


def load_problems(path: Path, start: int = 0, count: int | None = None) -> list[dict]:
    """Problèmes `[start, start + count)` d'un JSONL ; au plus MAX_PROBLEMS."""
    if start < 0 or (count is not None and count < 1):
        raise HarnessError("start doit être positif et count au moins 1")
    try:
        lines = [ln for ln in path.read_text("utf-8").splitlines() if ln.strip()]
    except OSError as exc:
        raise HarnessError(f"données illisibles : {path} ({exc})", 1) from exc
    selected = lines[start:] if count is None else lines[start : start + count]
    if len(selected) > MAX_PROBLEMS:
        raise HarnessError(f"lot de {len(selected)} problèmes refusé : {MAX_PROBLEMS} au plus")
    if not selected:
        raise HarnessError("lot vide")
    problems = []
    for offset, line in enumerate(selected):
        index = start + offset
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise HarnessError(f"{path}:{index + 1} : JSON invalide", 1) from exc
        if not isinstance(record, dict):
            raise HarnessError(f"{path}:{index + 1} : objet JSON attendu", 1)
        if record.get("split") != TRAIN_SPLIT:
            raise HarnessError(f"{path}:{index + 1} : split {record.get('split')!r} refusé")
        prompt = next((record[k] for k in _PROMPT_KEYS if isinstance(record.get(k), str)), None)
        if prompt is None:
            raise HarnessError(f"{path}:{index + 1} : champ question ou problem absent", 1)
        problems.append({"index": index, "id": str(record.get("id", index)), "prompt": prompt})
    return problems


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_hashes(work: Path) -> dict[str, str]:
    """sha256 des octets bruts de chaque tenseur safetensors de `work/`."""
    from slm_weight_editing.safetensors_file import open_checkpoint

    index = open_checkpoint(work)
    return {name: hashlib.sha256(index[name].read_bytes()).hexdigest() for name in sorted(index)}


def work_file_hashes(work: Path) -> dict[str, str]:
    """sha256 des autres fichiers du checkpoint (config, generation_config, tokenizer...)."""
    work = Path(work)
    return {
        f.relative_to(work).as_posix(): _sha256_file(f)
        for f in sorted(work.rglob("*"))
        if f.is_file() and f.suffix != ".safetensors"
    }


THINKING_MODES = ("on", "off")
THINKING_RULE = (
    "--thinking on|off obligatoire : le mode raisonnement est explicite à chaque lot "
    "(forme permise : run-batch ... --thinking on, ou --thinking off)"
)


def check_thinking(thinking: str | None) -> str:
    """Refuse un mode absent ou hors on/off ; message = règle + forme permise."""
    if thinking is None:
        raise HarnessError(f"lot refusé, aucun mode raisonnement : {THINKING_RULE}")
    if thinking not in THINKING_MODES:
        raise HarnessError(f"lot refusé, --thinking {thinking!r} invalide : {THINKING_RULE}")
    return thinking


def batches_by_thinking(directory: str | Path) -> dict[str, int]:
    """Lots journalisés par mode raisonnement appliqué.

    Ignorées : lignes batch sans mode, et lots en prompt brut (`raw`), où le mode est sans effet.
    """
    counts = dict.fromkeys(THINKING_MODES, 0)
    for entry in read_journal(directory):
        if entry.get("event") != "batch" or entry.get("thinking") not in counts:
            continue
        if (entry.get("settings") or {}).get("prompt_format") == "raw":
            continue
        counts[entry["thinking"]] += 1
    return counts


def _generation_settings(prompt_format: str, dtype: str, thinking: str) -> dict:
    return {
        "do_sample": False,
        "num_beams": 1,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_format": prompt_format,
        # Mode appliqué : None sans gabarit de chat (prompt_format "raw"), où il est sans effet.
        "thinking": thinking if prompt_format == "chat_template" else None,
        "dtype": dtype,
        "inference_mode": True,
        "requires_grad": False,
    }


def _cuda_available() -> bool:
    """Seul point qui interroge le pilote CUDA (remplacé dans les tests)."""
    import torch

    return bool(torch.cuda.is_available())


def resolve_device(requested: str) -> str:
    """`auto` : cuda si disponible, sinon cpu ; `cuda` sans GPU est refusé (pas de repli muet)."""
    if requested not in DEVICES:
        raise HarnessError(f"appareil {requested!r} refusé : auto, cpu ou cuda")
    if requested == "cpu":
        return "cpu"
    if _cuda_available():
        return "cuda"
    if requested == "cuda":
        raise HarnessError("--device cuda refusé : aucun GPU CUDA disponible")
    return "cpu"


def device_info(device: str) -> dict:
    """Appareil, GPU et versions de torch et de CUDA, journalisés dans chaque lot."""
    import torch

    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    return {
        "device": device,
        "gpu_name": gpu,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _check_device_unchanged(journal: list[dict], device: str) -> None:
    """L'appareil d'une séance est fixé par son premier lot : le décodage glouton peut différer
    entre CPU et GPU, un changement fausserait la comparaison des lots."""
    # Un `reserve` sans appareil date d'avant `--device` : ces lots ont tourné sur CPU.
    previous = {e.get("device", "cpu") for e in journal if e.get("event") == "reserve"}
    if previous and previous != {device}:
        raise HarnessError(
            f"changement d'appareil refusé : la séance tourne sur {sorted(previous)[0]}, "
            f"pas sur {device}"
        )


# Marge GPU en plus des poids : cache KV (4096 jetons), activations, contexte CUDA.
CUDA_MARGIN_BYTES = 1 << 30
CUDA_MARGIN_RATIO = 0.1
_DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "F32": 4, "F16": 2, "BF16": 2}


def _cuda_free_bytes() -> int:
    """Mémoire libre du GPU 0 (remplacé dans les tests)."""
    import torch

    return int(torch.cuda.mem_get_info(0)[0])


def _checkpoint_dtype(work: Path) -> str | None:
    """dtype déclaré par config.json (celui que charge `dtype="auto"`), None s'il manque."""
    try:
        config = json.loads((work / "config.json").read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    value = config.get("dtype") or config.get("torch_dtype")
    return str(value).removeprefix("torch.") if value else None


def weights_bytes(work: Path) -> tuple[int, str | None]:
    """Octets des poids une fois chargés au dtype du checkpoint, et ce dtype."""
    from math import prod

    from slm_weight_editing.safetensors_file import open_checkpoint

    dtype = _checkpoint_dtype(work)
    loaded = _DTYPE_BYTES.get(dtype or "")
    total = 0
    for t in open_checkpoint(work).values():
        stored = t.end - t.start
        floating = t.dtype in _DTYPE_BYTES
        total += prod(t.shape) * loaded if loaded and floating else stored
    return total, dtype


def check_cuda_memory(work: Path) -> None:
    """Refuse le lot avant sa réservation si les poids ne tiennent pas dans le GPU.

    Pas de conversion implicite (fp32 vers bf16) : elle changerait le décodage glouton.
    """
    need, dtype = weights_bytes(work)
    required = int(need * (1 + CUDA_MARGIN_RATIO)) + CUDA_MARGIN_BYTES
    free = _cuda_free_bytes()
    if required <= free:
        return
    gib = 1 << 30
    detail = (
        f"poids {need / gib:.1f} Gio ({dtype or 'dtype inconnu'}) + marge, "
        f"{required / gib:.1f} Gio requis, {free / gib:.1f} Gio libres sur le GPU"
    )
    hint = (
        " ; checkpoint float32 : pas de conversion en bf16, elle changerait le décodage"
        if dtype == "float32"
        else ""
    )
    raise HarnessError(f"--device cuda refusé : mémoire GPU insuffisante ({detail}){hint}")


def _generate(
    work: Path, problems: list[dict], device: str, thinking: str
) -> tuple[dict, list[dict]]:
    import gc

    import torch

    try:
        return _generate_on(work, problems, device, thinking)
    finally:
        # Les poids sont rechargés à chaque lot : rien ne doit rester sur le GPU entre deux lots.
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def _generate_on(
    work: Path, problems: list[dict], device: str, thinking: str
) -> tuple[dict, list[dict]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(work, local_files_only=True)
    # dtype="auto" : celui du checkpoint (bf16 sur CUDA comme sur CPU si le modèle est bf16).
    model = AutoModelForCausalLM.from_pretrained(work, local_files_only=True, dtype="auto")
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    eos = model.config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos) if isinstance(eos, list) else ({eos} if eos is not None else set())
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(eos_ids, default=0)
    model.generation_config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        temperature=None,
        top_p=None,
        top_k=None,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=sorted(eos_ids) or None,
        pad_token_id=pad,
    )
    use_chat = bool(getattr(tokenizer, "chat_template", None))
    outputs = []
    with torch.inference_mode():
        for problem in problems:
            if use_chat:
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": problem["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=thinking == "on",
                )
            else:
                text = problem["prompt"]
            enc = tokenizer(text, return_tensors="pt", add_special_tokens=not use_chat).to(device)
            out = model.generate(**enc)
            new = out[0, enc["input_ids"].shape[1] :].tolist()
            reason = "stop" if new and new[-1] in eos_ids else "length"
            outputs.append(
                {
                    "id": problem["id"],
                    "text": tokenizer.decode(new, skip_special_tokens=True),
                    "new_tokens": len(new),
                    "done_reason": reason,
                }
            )
    settings = _generation_settings(
        "chat_template" if use_chat else "raw", str(model.dtype), thinking
    )
    return settings, outputs


def run_batch(
    session_id: str,
    dataset: str,
    split: str,
    data_path: str | Path,
    *,
    thinking: str | None = None,
    start: int = 0,
    count: int | None = None,
    sessions_root: str | Path = DEFAULT_SESSIONS_ROOT,
    device: str = "cpu",
) -> dict:
    """Lance un lot : contrôles, rechargement de `work/`, génération, journal, décompte.

    `device` : cpu (défaut de l'API), cuda ou auto ; la CLI passe auto par défaut. L'appareil
    est fixé par le premier lot de la séance (un autre est refusé avant toute réservation).
    `thinking` ("on" ou "off") est obligatoire : refus avant tout calcul et tout décompte.
    Il devient `enable_thinking` du gabarit de chat ; sans gabarit (prompt brut), sans effet :
    la ligne `batch` garde le mode demandé, `settings.thinking` vaut None et le lot n'est pas
    compté par `batches_by_thinking`.
    """
    thinking = check_thinking(thinking)
    resolved = check_data_request(dataset, split, data_path)
    directory = session_dir(session_id, sessions_root)
    read_state(directory)
    with _session_lock(directory):
        recover_detach(directory)
        state = read_state(directory)
        if state.frozen:
            raise HarnessError("séance gelée : plus aucun lot")
        used = used_batches(directory, state)
        if used >= state.budget:
            raise HarnessError(f"budget épuisé : {used}/{state.budget} lots")
        problems = load_problems(resolved, start, count)
        actual_device = resolve_device(device)
        _check_device_unchanged(read_journal(directory), actual_device)
        work = directory / WORK_DIR
        if actual_device == "cuda":
            check_cuda_memory(work)
        hashes = tensor_hashes(work)
        files = work_file_hashes(work)
        data_sha256 = _sha256_file(resolved)
        number = used + 1
        # Réservation avant la génération : un échec d'écriture ne génère rien, un plantage
        # pendant la génération consomme le lot.
        _write_state(directory, dataclasses.replace(state, used=number, updated_at=_now()))
        started = _now()
        _append_journal(
            directory,
            {
                "event": "reserve",
                "batch": number,
                "budget": state.budget,
                "device": actual_device,
                "at": started,
            },
        )
        settings, outputs = _generate(work, problems, actual_device, thinking)
        entry = {
            "event": "batch",
            "batch": number,
            "budget": state.budget,
            "remaining": state.budget - number,
            "thinking": thinking,
            "settings": settings,
            "device": device_info(actual_device),
            "dataset": dataset,
            "split": split,
            "data_path": str(resolved),
            "data_sha256": data_sha256,
            "problems": problems,
            "outputs": outputs,
            "tensors_sha256": hashes,
            "files_sha256": files,
            "started_at": started,
            "finished_at": _now(),
        }
        _append_journal(directory, entry)
        return entry


def add_parser(sub: argparse._SubParsersAction) -> None:
    root_help = f"dossier des séances (défaut : {DEFAULT_SESSIONS_ROOT})"
    op = sub.add_parser(
        "session-open",
        help="ouvre une séance d'édition à budget de lots fixé",
        description="Copie le checkpoint de base dans work/ et fixe le budget (10, 25 ou 50).",
    )
    op.add_argument("--session", required=True, help="identifiant de la séance")
    op.add_argument("--budget", required=True, type=int, help="10, 25 ou 50 lots")
    op.add_argument("--base-checkpoint", required=True, help="dossier safetensors HF de base")
    op.add_argument("--base-revision", help="révision HF du checkpoint de base")
    op.add_argument("--sessions-root", default=DEFAULT_SESSIONS_ROOT, help=root_help)
    rb = sub.add_parser(
        "run-batch",
        help="lance un lot d'inférence sur un split train (compté contre le budget)",
        description=(
            f"Génération gloutonne, max_new_tokens {MAX_NEW_TOKENS}, au plus {MAX_PROBLEMS} "
            "problèmes, poids rechargés depuis work/ ; une ligne par lot dans journal.jsonl."
        ),
    )
    rb.add_argument("--session", required=True)
    rb.add_argument("--dataset", required=True, help="gsm8k ou math")
    rb.add_argument("--split", required=True, help="train seulement")
    rb.add_argument("--data", required=True, help="fichier JSONL local du split train")
    rb.add_argument(
        "--device",
        choices=DEVICES,
        default="auto",
        help="auto (défaut : cuda si disponible, sinon cpu), cpu ou cuda ; fixé par le premier lot",
    )
    rb.add_argument(
        "--thinking",
        help="on ou off, obligatoire : active ou non le raisonnement du gabarit de chat",
    )
    rb.add_argument("--start", type=int, default=0, help="premier problème (défaut 0)")
    rb.add_argument("--count", type=int, help="nombre de problèmes (défaut : jusqu'à la fin)")
    root_help += " ; depuis un espace de séance, celui de workspace.json seulement"
    rb.add_argument("--sessions-root", help=root_help)
    st = sub.add_parser("session-status", help="budget, lots consommés et gel d'une séance")
    st.add_argument("--session", required=True)
    st.add_argument("--sessions-root", help=root_help)
    ul = sub.add_parser(
        "session-unlock",
        help="retire le verrou orphelin d'une séance (processus mort) ; réservé à Anaël",
        description="Refuse si le processus du verrou est vivant ; journalise une ligne unlock.",
    )
    ul.add_argument("--session", required=True)
    ul.add_argument("--sessions-root", default=DEFAULT_SESSIONS_ROOT)
    dl = sub.add_parser(
        "detach-lm-head",
        help="sépare lm_head des embeddings liés dans work/ (une fois ; ni lot ni probe)",
        description=(
            "Copie embed_tokens en lm_head.weight dans work/ et passe tie_word_embeddings à "
            "false ; journalise une ligne detach_lm_head. Refusé après le gel ou si déjà fait."
        ),
    )
    dl.add_argument("--session", required=True)
    dl.add_argument("--sessions-root", help=root_help)
    for p in (op, rb, st, ul, dl):
        p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    try:
        if args.command == "session-open":
            state = open_session(
                args.session,
                args.budget,
                args.base_checkpoint,
                base_revision=args.base_revision,
                sessions_root=args.sessions_root,
            )
            print(f"Séance {state.session_id} ouverte : budget {state.budget} lots")
            print(CEILING_NOTE)
        elif args.command == "run-batch":
            check_thinking(args.thinking)
            root = bind_workspace(args.session, args.sessions_root, args.data)
            entry = run_batch(
                args.session,
                args.dataset,
                args.split,
                args.data,
                start=args.start,
                count=args.count,
                thinking=args.thinking,
                sessions_root=root,
                device=args.device,
            )
            print(
                f"Lot {entry['batch']}/{entry['budget']} : {len(entry['problems'])} problèmes, "
                f"reste {entry['remaining']} lots (appareil {entry['device']['device']})"
            )
        elif args.command == "detach-lm-head":
            from slm_weight_editing.lm_head import run_detach

            return run_detach(args)
        elif args.command == "session-unlock":
            entry = unlock_session(args.session, args.sessions_root)
            if entry is None:
                print(f"Séance {args.session} : aucun verrou à retirer")
            else:
                what = f"PID {entry['pid']} mort" if entry["pid"] else "verrou illisible"
                print(f"Séance {args.session} : verrou retiré ({what}), ligne unlock journalisée")
        else:
            root = bind_workspace(args.session, args.sessions_root)
            directory = session_dir(args.session, root)
            state = read_state(directory)
            used = used_batches(directory, state)
            print(
                f"Séance {state.session_id} : {used}/{state.budget} lots, "
                f"reste {state.budget - used}, gelée : {'oui' if state.frozen else 'non'}"
            )
            modes = batches_by_thinking(directory)
            print("Lots par mode raisonnement : " + ", ".join(f"{m} {modes[m]}" for m in modes))
            print(CEILING_NOTE)
    except HarnessError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        if args.command in ("run-batch", "session-status"):
            print(EDITOR_WAY, file=sys.stderr)
        return exc.exit_code
    except OSError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    return 0
