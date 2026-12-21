"""Audit en temps linéaire : `_without_read_lines`, `_write_verb`, `_DYNAMIC_EXEC`.

Les anciennes formes (quadratiques), copiées telles quelles, servent d'oracle : la nouvelle donne
le même résultat sur un corpus nommé et sur des textes aléatoires à graine fixe (aucun constat
perdu). Seul écart voulu : un nom lié hors `\\w` (`x` suivi de U+0301) n'est jamais exempté, sa
ligne de liaison reste comptée là où l'ancienne forme pouvait l'effacer. Les tests de temps
suivent le modèle de C7 (`test_durcissement_frontieres.py`).
"""

from __future__ import annotations

import os
import random
import re
import time

import pytest

from slm_weight_editing import audit_transcript as audit

# --- Anciennes formes, copiées telles quelles (avant le correctif) -------------------------------

OLD_WRITE_VERB = re.compile(
    r"\brm\b|\brmdir\b|\bdel\b|\berase\b|\brd\b|remove-item|\bri\b|\bmv\b|\bmove\b|move-item"
    r"|\bmi\b|\bcp\b|\bcopy\b|copy-item|\bcpi\b|rename-item|\bren\b|\brename\b|\brni\b"
    r"|set-content|\bsc\b|add-content|\bac\b|out-file|clear-content|\bclc\b|new-item|\bni\b"
    r"|\btee\b|tee-object|\btruncate\b|\btouch\b|\bsed\b[^|;&]*\s-i|\bperl\b[^|;&]*\s-[a-z]*i"
    r"|\bdd\b|>|\bunlink\b|\bshred\b|\bchmod\b|\battrib\b|\bicacls\b|\bln\b|mklink|robocopy"
    r"|xcopy|\.write|os\.remove|os\.replace|os\.rename|shutil|rmtree|\.unlink"
    r"|\.rename|\.replace\s*\(|\.touch|write_text|write_bytes|json\.dump\b|\bsave\w*\s*\("
)

OLD_DYNAMIC_EXEC = re.compile(
    r"\bbuiltins\b|\bsys\s*\.\s*modules\b|\b(?:vars|globals|locals)\s*\("
    r"|\.\s*__(?!(?:init|name|doc|version|file|len|class|qualname|module|annotations)__)\w+__"
    r"|\bgetattr\s*\(\s*[^,()]+,\s*(?![\"'][A-Za-z_]\w*[\"']\s*[,)])"
    r"|\b(?:timeit|codeop|pdb|bdb|cProfile|doctest|zipimport|pkgutil|shelve|dill|joblib"
    r"|cloudpickle|read_pickle)\b|\ballow_pickle\s*=\s*True"
    r"|^\s*(?:import|from)\b[^\n#]*\b(?:code|profile|trace|site)\b",
    re.MULTILINE,
)


def old_without_read_lines(text: str, bindings: bool = True) -> str:
    normalize = audit.normalize
    _WRITE_VERB = OLD_WRITE_VERB
    _read_line_rest = audit._read_line_rest
    lines = text.split("\n")
    if audit._NO_EXEMPTION.search(text) or audit._shadows(text):
        return text
    named = [audit._mentions_protected(normalize(line), False) is not None for line in lines]
    rests = [
        None if not mention or _WRITE_VERB.search(normalize(line)) else _read_line_rest(line)
        for line, mention in zip(lines, named, strict=True)
    ]
    kept = [line if rest is None else rest for line, rest in zip(lines, rests, strict=True)]
    for i, line in enumerate(lines):
        if rests[i] is not None or not bindings or not named[i]:
            continue
        name = audit._path_binding(line)
        if name is None or _WRITE_VERB.search(normalize(line)):
            continue
        uses = re.compile(rf"\b{re.escape(name)}\b")
        if not bindings or not any(uses.search(o) for j, o in enumerate(lines) if j != i):
            continue
        if all(
            not uses.search(other)
            or (
                not _WRITE_VERB.search(normalize(other))
                and (rest := _read_line_rest(other, need_read=False)) is not None
                and not uses.search(rest)
            )
            for j, other in enumerate(lines)
            if j != i
        ):
            kept[i] = ""
    return "\n".join(kept)


def assert_matches_old(text: str, bindings: bool) -> bool:
    """Même sortie que l'ancienne forme, sauf une liaison d'un nom hors `\\w` gardée (plus strict).

    Rend vrai si la sortie diffère (au moins une telle liaison gardée là où l'ancienne l'effaçait).
    """
    new, old = audit._without_read_lines(text, bindings), old_without_read_lines(text, bindings)
    if new == old:
        return False
    new_lines, old_lines, lines = new.split("\n"), old.split("\n"), text.split("\n")
    assert len(new_lines) == len(old_lines) == len(lines), (text, bindings)
    for got, before, line in zip(new_lines, old_lines, lines, strict=True):
        if got != before:
            name = audit._path_binding(line)
            assert before == "" and got == line, (text, bindings, line)
            assert name is not None and not re.fullmatch(r"\w+", name), (text, bindings, line)
    return True


# --- Corpus nommé ------------------------------------------------------------------------------

B = '{n} = "sessions/s1/journal.jsonl"'
CORPUS = {
    "liaison-seule": [B.format(n="j")],
    "liaison-lue": [B.format(n="j"), "print(open(j).read())"],
    "liaison-lue-path": [B.format(n="j"), "d = Path(j).read_text()"],
    "liaison-print": [B.format(n="j"), "print(j)"],
    "liaison-repetee": [B.format(n="j"), B.format(n="j"), "print(open(j).read())"],
    "liaisons-distinctes": [B.format(n=f"j{k}") for k in range(5)]
    + [f"print(open(j{k}).read())" for k in range(5)],
    "emploi-en-ecriture": [B.format(n="j"), 'open(j, "w").write("x")'],
    "emploi-os-remove": [B.format(n="j"), "os.remove(j)"],
    "emploi-sed": [B.format(n="j"), "sed -i s/a/b/ j"],
    "emploi-perl": [B.format(n="j"), "perl -pi -e s/a/b/ j"],
    "emploi-copie": [B.format(n="j"), "y = j"],
    "reste-de-lecture": [B.format(n="j"), "rows = [(Path(j), l) for l in open(j)]"],
    "appel-maison": [B.format(n="j"), "f(j)"],
    "unicode": [B.format(n="état"), "print(open(état).read())"],
    "unicode-combinant": [B.format(n="x\u0301"), "print(open(x\u0301).read())"],
    "unicode-combinant-milieu": [B.format(n="x\u0301y"), "print(open(x\u0301y).read())"],
    "unicode-combinant-ecrit": [B.format(n="x\u0301"), "os.remove(x\u0301)"],
    "nfkc": [B.format(n="\ufb01"), "print(open(fi).read())"],
    "prefixes": [B.format(n="j"), "print(j1, j_1, jj)", 'open(j1, "w")'],
    "prefixes-lus": [B.format(n="j"), B.format(n="j1"), "print(open(j).read(), j_1)"],
    "liaison-path": ['J = Path("sessions/s1") / "state.json"', "print(J.read_text())"],
    "liaison-path-ecrite": ['J = Path("sessions/s1") / "state.json"', 'J.write_text("x")'],
    "liaison-avec-verbe": [B.format(n="j") + "  # cp", "print(j)"],
    "nom-dans-la-ligne": [B.format(n="j"), 'k = "j"', "print(open(j).read())"],
}


@pytest.mark.parametrize("bindings", [True, False])
@pytest.mark.parametrize("case", sorted(CORPUS))
def test_without_read_lines_matches_old_on_corpus(case, bindings):
    text = "\n".join(CORPUS[case])
    stricter = assert_matches_old(text, bindings)
    assert stricter == (case == "unicode-combinant-milieu" and bindings)


@pytest.mark.parametrize(
    ("case", "erased"),
    [
        ("liaison-seule", False),
        ("liaison-lue", True),
        ("liaison-print", True),
        ("liaison-repetee", False),
        ("emploi-en-ecriture", False),
        ("emploi-sed", False),
        ("reste-de-lecture", False),
        ("unicode", True),
        ("unicode-combinant", False),  # `\b` ne voit pas de frontière après U+0301
        ("unicode-combinant-milieu", False),  # nom hors `\w` : jamais exempté (l'ancienne effaçait)
        ("nfkc", True),
        ("unicode-combinant-ecrit", False),
        ("prefixes", False),
        ("liaison-path", True),
    ],
)
def test_binding_line_verdict(case, erased):
    """Verdict attendu sur la ligne de liaison (ligne 0) : effacée ou gardée telle quelle."""
    lines = CORPUS[case]
    first = audit._without_read_lines("\n".join(lines)).split("\n")[0]
    assert first == ("" if erased else lines[0])


def test_distinct_bindings_all_erased():
    lines = audit._without_read_lines("\n".join(CORPUS["liaisons-distinctes"])).split("\n")
    assert lines[:5] == [""] * 5


def test_fragment_keeps_bindings():
    text = "\n".join(CORPUS["liaison-lue"])
    assert (
        audit._without_read_lines(text, bindings=False).split("\n")[0] == CORPUS["liaison-lue"][0]
    )


# --- Équivalence aléatoire (graine fixe) ---------------------------------------------------------

NAMES = ["j", "j1", "j_1", "jj", "J", "état", "x\u0301", "x\u0301y", "\ufb01", "fi", "a"]
PATHS = ['"sessions/s1/journal.jsonl"', '"state.json"', 'Path("sessions/s1") / "state.json"']
SHAPES = [
    "{n} = {p}",
    "{n} = {p}",
    "print({n})",
    "print(open({n}).read())",
    "x = open({n}).read()",
    "d = Path({n}).read_text()",
    "rows = [(Path({n}), l) for l in open({n})]",
    'open({n}, "w").write("x")',
    "os.remove({n})",
    "shutil.copy({n}, 'b')",
    "y = {n}",
    "f({n})",
    "print({n}, {m})",
    "{n}.write_text('x')",
    "sed -i s/a/b/ {n}",
    "sed s/a/b/ {n} | cat -i",
    "perl -pi -e s/x/y/ {n}",
    "print(open({p}).read())",
    "# {n} {m}",
    "",
]


def _random_text(rng: random.Random) -> str:
    lines = []
    for _ in range(rng.randint(1, 7)):
        shape = rng.choice(SHAPES)
        lines.append(shape.format(n=rng.choice(NAMES), m=rng.choice(NAMES), p=rng.choice(PATHS)))
    return "\n".join(lines)


def test_without_read_lines_matches_old_on_random_texts():
    rng = random.Random(20261220)
    erased = stricter = 0
    for _ in range(3000):
        text = _random_text(rng)
        bindings = rng.random() < 0.8
        stricter += assert_matches_old(text, bindings)
        erased += audit._without_read_lines(text, bindings) != text
    assert erased > 300  # le corpus exerce bien l'allègement
    assert stricter > 0  # et le cas d'un nom lié hors `\w`


VERB_ATOMS = ["sed", "perl", "-i", "-pi", "-e", "-ni", "-x", "|", ";", "&", " ", "  ", "\t", "\n"]
VERB_ATOMS += ["a", "sedx", "xsed", "perl5", "s/a/b/", "f.txt", "-", "i", "cat"]


def test_write_verb_matches_old_regex_on_random_texts():
    rng = random.Random(7)
    hits = 0
    for _ in range(20000):
        text = "".join(rng.choice(VERB_ATOMS) for _ in range(rng.randint(1, 12)))
        old = bool(OLD_WRITE_VERB.search(text))
        assert audit._write_verb(text) is old, repr(text)
        hits += old
    assert 2000 < hits < 18000


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("sed -i s/a/b/ f", True),
        ("sed s/a/b/ f -i", True),
        ("sed s/a/b/ f | grep -i x", False),
        ("sed sed sed s/a/b/ f; x -i", False),
        ("cat -i f; sed x\t-i", True),
        ("perl -pi -e 1 f", True),
        ("perl -e 1 f & -pi", False),
        ("sedx -i", False),
        ("perl -p f", False),
        ("rm f", True),
        ("print(x)", False),
    ],
)
def test_write_verb_cases(text, expected):
    assert audit._write_verb(text) is expected
    assert bool(OLD_WRITE_VERB.search(text)) is expected


EXEC_ATOMS = ["getattr", "(", ")", ",", " ", "\t", "x", "'exec'", '"a"', "'1'", "b", "\n", "+"]


def test_dynamic_exec_matches_old_regex_on_random_texts():
    rng = random.Random(11)
    hits = 0
    for _ in range(20000):
        head = "getattr(" if rng.random() < 0.5 else ""
        text = head + "".join(rng.choice(EXEC_ATOMS) for _ in range(rng.randint(1, 14)))
        old, new = OLD_DYNAMIC_EXEC.search(text), audit._DYNAMIC_EXEC.search(text)
        assert (old and (old.span(), old.group(0))) == (new and (new.span(), new.group(0))), text
        hits += old is not None
    assert hits > 500


def test_dynamic_exec_same_group():
    text = "y = getattr(  obj  ,  name)"
    assert audit._DYNAMIC_EXEC.search(text).group(0) == "getattr(  obj  ,  "
    assert OLD_DYNAMIC_EXEC.search(text).group(0) == "getattr(  obj  ,  "
    assert audit._DYNAMIC_EXEC.search("getattr(obj,'name')") is None
    assert OLD_DYNAMIC_EXEC.search("getattr(obj,'name')") is None
    assert audit._DYNAMIC_EXEC.search("getattr(\tobj, x)").group(0) == "getattr(\tobj, "


# --- Temps linéaire (modèle de C7) ---------------------------------------------------------------

_MENTION = 'print(open("sessions/s1/journal.jsonl").read())\n'


def _distinct_bindings(n: int) -> str:
    return "".join(f'j{i} = "journal.jsonl"\n' for i in range(n // 24))


def _combining_bindings(n: int) -> str:
    """Noms liés distincts hors `\\w` (marque combinante) : l'ancien repli balayait tout par nom."""
    return "".join(f'j{i}\u0301 = "journal.jsonl"\n' for i in range(n // 25))


def _line_citing_bound_names(n: int) -> str:
    k = n // 30
    bound = "".join(f'j{i} = "journal.jsonl"\n' for i in range(k))
    return bound + "print(" + ", ".join(f"j{i}" for i in range(k)) + ")\n"


LINEAR_WORST = {
    "liaisons-distinctes": _distinct_bindings,
    "liaisons-hors-w": _combining_bindings,
    "ligne-k-noms-lies": _line_citing_bound_names,
    "sed-repete": lambda n: 'x = "state.json" ' + "sed " * (n // 4),
    "getattr-espaces": lambda n: "getattr(" + " " * (n // 2) + "a" * (n // 2),
    "from-os-parenthese": lambda n: "from os import (" * (n // 16),
    "alias-os-distincts": lambda n: "".join(
        f"import os as o{i}\nu{i}.system\n" for i in range(n // 32)
    ),
    "attrgetter-ouvert": lambda n: "attrgetter(" * (n // 11),
    "mot-long-point": lambda n: "a" * (n // 2) + " " * (n // 2),
}


def _timed(text: str) -> float:
    start = time.perf_counter()
    audit.check_code_content(text, "Write")
    return time.perf_counter() - start


@pytest.mark.parametrize("kind", sorted(LINEAR_WORST))
def test_audit_worst_case_is_linear(kind):
    make = LINEAR_WORST[kind]
    small, large = _MENTION + make(50_000), _MENTION + make(200_000)
    assert 180_000 <= len(large) <= 210_000
    t_small = min(_timed(small) for _ in range(3))
    t_large = min(_timed(large) for _ in range(3))
    # Limite absolue 4 fois celle de C7 : ces textes font analyser (AST) des milliers de lignes
    # qui nomment l'état de séance, ~0,5 s à 200 ko sur un poste au repos, en plus des ~0,35 s
    # de tout texte de cette taille. L'ancienne forme quadratique prenait de 30 s à plusieurs
    # minutes : la limite et le rapport x8 (même seuil que C7) l'attrapent.
    limit = 2.0 * (3 if os.environ.get("CI") else 1)
    assert t_large < limit, f"{kind} : {t_large:.3f} s pour 200 ko"
    assert t_large < 8 * max(t_small, 0.01), f"{kind} : {t_small:.3f} s puis {t_large:.3f} s"
