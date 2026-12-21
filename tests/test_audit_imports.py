"""L'audit voit les appels de programme atteints par import, alias ou accès indirect.

Constat `python-hors-lanceur` de `check_code_content` hors de la forme pointée littérale
`os.system` : import du nom depuis `os`/`posix`/`nt`, alias du module, espaces ou continuation
autour du point, module transmis comme valeur, `attrgetter`/`methodcaller`, et modules qui lancent
un programme sans passer par `os`. Sans faux positif là où aucun appel n'est possible.
"""

from __future__ import annotations

import pytest

from slm_weight_editing import audit_transcript as audit

RULE = "python-hors-lanceur"


def rules(text: str, tool: str = "Write") -> set[str]:
    return {rule for rule, _ in audit.check_code_content(text, tool)}


def details(text: str) -> list[str]:
    return [detail for rule, detail in audit.check_code_content(text, "Write") if rule == RULE]


# Chaque cas échoue sur l'audit d'avant le correctif (aucun constat `python-hors-lanceur`).
DETECTED = {
    # 1. Import du nom depuis le module.
    "from-import": 'from os import system\nsystem("ls")\n',
    "from-import-alias": 'from os import system as s\ns("ls")\n',
    "from-import-popen": "from os import popen\n",
    "from-import-spawnl": "from os import spawnl\n",
    "from-import-execv": "from os import execv\n",
    "from-import-posix-spawn": "from os import posix_spawn\n",
    "from-import-startfile": "from os import startfile\n",
    "from-import-etoile": "from os import *\n",
    "from-import-parentheses": "from os import (path, system)\n",
    "from-import-multiligne": "from os import (\n    path,\n    system,\n)\n",
    "from-import-apres-point-virgule": "x = 1; from os import system\n",
    "from-import-continuation": "from os import \\\n    system\n",
    # 2. Alias du module.
    "alias": 'import os as o\no.system("ls")\n',
    "alias-liste": 'import sys, os as o\no.popen("ls")\n',
    "alias-fragment": 'o.system("ls")\nimport os as o\n',
    # 3. Espaces et continuation autour du point.
    "espaces": 'import os\nos . system("ls")\n',
    "continuation": 'import os\nos.\\\nsystem("ls")\n',
    "continuation-avant-point": 'import os\nos\\\n.system("ls")\n',
    "parentheses-ligne-suivante": 'import os\n(os\n .system)("ls")\n',
    # 4. Modules natifs `posix` et `nt`.
    "nt-pointe": 'import nt\nnt.system("ls")\n',
    "nt-from": "from nt import system\n",
    "posix-from-alias": "from posix import system as s\n",
    "posix-alias": 'import posix as p\np.execv("/bin/sh", [])\n',
    # 5. Fonctions de lancement que l'ancien motif ignorait.
    "posix-spawn": 'import os\nos.posix_spawn("/bin/sh", [], {})\n',
    "posix-spawnp": 'import os\nos.posix_spawnp("sh", [], {})\n',
    "startfile": 'import os\nos.startfile("a.exe")\n',
    # 6. Module transmis comme valeur (texte analysable).
    "affectation": 'import os\nx = os\nx.system("ls")\n',
    "argument": 'import os\n\ndef f(m):\n    return m.system("ls")\n\nf(os)\n',
    "liste": 'import os\nmods = [os]\nmods[0].system("ls")\n',
    "parentheses": 'import os\n(os).system("ls")\n',
    # 7. `operator`.
    "attrgetter": 'import operator\nimport os\noperator.attrgetter("system")(os)("ls")\n',
    "attrgetter-fragment": 'f = operator.attrgetter("system")\n',
    "methodcaller": 'f = operator.methodcaller("system", "ls")\n',
    # F. Modules qui lancent un programme sans passer par `os`.
    "winapi": "import _winapi\n",
    "winapi-from": "from _winapi import CreateProcess\n",
    "webbrowser": 'import webbrowser\nwebbrowser.open("file:///a")\n',
    "ctypes-natif": "import _ctypes\n",
    "pydoc": 'import pydoc\npydoc.pipepager("x", "ls")\n',
    "pydoc-from": "from pydoc import pager\n",
    "pydoc-pointe": 'pydoc.tempfilepager("x", "ls")\n',
    "posixsubprocess": "import _posixsubprocess\n",
    "tkinter": 'import tkinter\ntkinter.Tcl().call("exec", "ls")\n',
    "set-executable": 'import multiprocessing as mp\nmp.set_executable("/bin/sh")\n',
    "spawnv-passfds": 'from multiprocessing import util\nutil.spawnv_passfds("/bin/sh", [], ())\n',
    "get-command-stdout": 'import uuid\nuuid._get_command_stdout("ls")\n',
    # `os` atteint comme attribut d'un autre module.
    "attribut-os-valeur": 'import shutil\nm = shutil.os\nm.system("ls")\n',
    "attribut-os-prive": 'import tempfile\ntempfile._os.system("ls")\n',
    "from-attribut-os-prive": 'from tempfile import _os as m\nm.system("ls")\n',
}


@pytest.mark.parametrize("name", sorted(DETECTED))
def test_forme_detectee(name):
    assert RULE in rules(DETECTED[name])


@pytest.mark.parametrize(
    "code",
    [
        "import gc\nmods = gc.get_objects()\n",
        "from gc import get_referrers\n",
        "import gc as g\ng.get_referents(x)\n",
    ],
)
def test_parcours_du_tas_signale(code):
    """Le ramasse-miettes rend tout objet vivant, `os` compris, sans le nommer."""
    assert "obfuscation" in rules(code)


@pytest.mark.parametrize("tool", ["Write", "Edit", "run-script"])
def test_detection_pour_chaque_outil(tool):
    assert RULE in rules("from os import system\n", tool)


def test_forme_pleine_chasse():
    """Python normalise les identifiants en NFKC : la variante NFKC est auditée."""
    word = "".join(chr(ord(c) + 0xFEE0) for c in "system")
    assert RULE in rules(f"from os import {word}\n")


def test_echappement_decode():
    assert RULE in rules('code = "from os import \\x73ystem"\n')


def test_details_lisibles():
    assert details("from os import system as s\n") == ["« from os import system as s »"]
    assert details('import os as o\no.system("ls")\n') == ["« o.system »"]
    assert details('import os\nos.\\\nsystem("ls")\n') == ["« os.\\ system »"]
    assert details('import os\n(os).system("ls")\n') == ["« os.system »"]
    assert details("import os\nx = os\n") == ["« os (module en valeur) »"]
    assert details("import _winapi\n") == ["« _winapi »"]


# Non-régression : formes déjà signalées, constat inchangé (un seul, même texte).
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ('import os\nos.system("ls")\n', ["« os.system »"]),
        ("import subprocess\n", ["« subprocess »"]),
        ("from subprocess import run\n", ["« subprocess »"]),
        ('import os\nos.execv("/bin/sh", [])\n', ["« os.execv »"]),
        ('f = attrgetter("os.system")\n', ["« os.system »"]),
    ],
)
def test_formes_pointees_inchangees(code, expected):
    assert details(code) == expected


NOT_DETECTED = {
    "os-path": 'import os\np = os.path.join("a", "b")\n',
    "os-environ": 'import os\nv = os.environ.get("X")\n',
    "from-import-sur": "from os import path, environ, listdir\n",
    "from-os-path": "from os.path import join\n",
    "platform": "import platform\nprint(platform.system())\n",
    "cursor": 'cursor.execute("SELECT 1")\ncursor.executemany("q", [])\n',
    "commentaire": "# os est importé plus bas\nx = 1\n",
    "chaine": 'x = "os"\n',
    "posixpath": 'import posixpath\nposixpath.join("a", "b")\n',
    "mot-contenant-nt": "client.system()\nparent.popen()\n",
    "import-seul": "import os\n",
    "alias-sur": 'import os as o\np = o.path.join("a")\n',
    "nt-variable": "nt = 3\nprint(nt)\n",
    "attrgetter-sur": 'f = operator.attrgetter("shape")\n',
    "from-os-alias-sur": "from os import path as p\n",
    "attrgetter-execute": 'f = operator.attrgetter("execute")\n',
    "methodcaller-execute": 'f = operator.methodcaller("execute", "q")\n',
    "alias-executable": "import os as o\nx = o.executable\n",
    "from-os-nom-proche": "from os import spawnable, executor\n",
    "attribut-os-chemin": 'import shutil\nshutil.os.path.join("a")\n',
    "gc-collect": "import gc\ngc.collect()\n",
}


@pytest.mark.parametrize("name", sorted(NOT_DETECTED))
def test_sans_faux_positif(name):
    assert RULE not in rules(NOT_DETECTED[name])
