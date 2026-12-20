"""L'audit voit aussi la forme NFKC du texte, comme Python pour les identifiants (PEP 3131)."""

from __future__ import annotations

import ast
import random
import time
import unicodedata

import pytest

from slm_weight_editing import audit_transcript as audit


def fullwidth(word: str) -> str:
    """Forme pleine chasse des lettres ASCII d'un mot (les autres caractères restent tels quels)."""
    return "".join(chr(ord(c) + 0xFEE0) if c.isascii() and c.isalpha() else c for c in word)


def rules(text: str, tool: str = "Write") -> set[str]:
    return {rule for rule, _ in audit.check_code_content(text, tool)}


def test_nom_pleine_chasse_lie_au_journal():
    code = f'import os\nj = "sessions/s1/journal.jsonl"\nprint(j)\nos.remove({fullwidth("j")})\n'
    assert "etat-seance" in rules(code)


def test_echappement_vers_pleine_chasse():
    code = 'import os\nx = "\\uff4aournal.jsonl"\nos.remove(x)\n'
    assert "etat-seance" in rules(code)


@pytest.mark.parametrize(
    ("code", "rule"),
    [
        (f"import {fullwidth('subprocess')}\n", "python-hors-lanceur"),
        (f"x = {fullwidth('globals')}()\n", "obfuscation"),
        (f"x = {fullwidth('builtins')}\n", "obfuscation"),
    ],
)
def test_noms_sensibles_en_pleine_chasse(code, rule):
    assert rule in rules(code)


def test_redefinition_pleine_chasse_de_open_annule_l_exemption():
    read = 'print(open("sessions/s1/journal.jsonl").read())\n'
    assert rules(read, "run-script") == set()
    code = f"{fullwidth('open')} = lambda p: p\n" + read
    assert "etat-seance" in rules(code, "run-script")


TEMPLATES = (
    ("import {w}", "subprocess"),
    ("x = {w}()", "globals"),
    ("x = {w}", "builtins"),
    ("import os\n{w}.remove('sessions/s1/state.json')", "os"),
    ("j = 'sessions/s1/journal.jsonl'\nprint(j)\nos.remove({w})", "j"),
    ("{w} = print\nprint(open('sessions/s1/journal.jsonl').read())", "open"),
)


def test_fuzz_pleine_chasse_garde_les_constats_ascii():
    rng = random.Random(20261220)
    start = time.monotonic()
    checked = 0
    for template, word in TEMPLATES:
        expected = rules(template.format(w=word), "run-script")
        assert expected, template
        for _ in range(15):
            mixed = "".join(fullwidth(c) if rng.random() < 0.6 else c for c in word)
            if mixed == word:
                mixed = fullwidth(word)
            code = template.format(w=mixed)
            ast.parse(code)
            assert unicodedata.normalize("NFKC", mixed) == word
            assert expected <= rules(code, "run-script"), code
            checked += 1
    assert checked == 15 * len(TEMPLATES)
    assert time.monotonic() - start < 5


ASCII_CASES = (
    (
        'j = "sessions/s1/journal.jsonl"\nprint(j)\nos.remove(j)\n',
        [("etat-seance", "écriture ou mention visant « journal.jsonl »")],
    ),
    ('print(open("sessions/s1/journal.jsonl").read())\n', []),
    (
        "import subprocess\nx = globals()\n",
        [
            ("obfuscation", "« subprocess »"),
            ("python-hors-lanceur", "« subprocess »"),
            ("obfuscation", "« globals( »"),
        ],
    ),
    (
        'import os\nos.remove("\\x73essions/s1/state.json")\n',
        [("etat-seance", "écriture ou mention visant « state.json »")],
    ),
    ("x = 1\n", []),
)


@pytest.mark.parametrize(("code", "expected"), ASCII_CASES)
def test_texte_ascii_inchange(code, expected):
    decoded = audit.decode_escapes(code)
    assert audit._variants(code) == ([code] if decoded == code else [code, decoded])
    assert audit.check_code_content(code, "Write") == expected
