"""The documents and comments name files that exist, and scripts/README.md lists every script."""
import ast
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", ".claude", ".venv", "venv", "runs", "outputs", "out", "checkpoints", "__pycache__", ".pytest_cache"}
# A script that docs/next-steps.md proposes to write.
PROPOSED = {"scripts/make_synthetic_lattices.py"}
KINDS = {".py", ".md", ".html", ".js", ".css", ".cpp", ".h", ".cs", ".ps1", ".uplugin"}


def files():
    """What git tracks, or everything outside the folders it ignores where there is no git."""
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, check=True).stdout
        return [ROOT / f for f in out.decode("utf-8").split("\0") if f and (ROOT / f).is_file()]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in ROOT.rglob("*") if p.is_file() and not SKIP & set(p.relative_to(ROOT).parts)]


FILES = files()
name = lambda p: p.relative_to(ROOT).as_posix()
DOCS = [p for p in FILES if p.suffix == ".md"]


@pytest.mark.parametrize("path", DOCS, ids=name)
def test_links_in_documents(path):
    text = re.sub(r"```.*?```|`[^`\n]*`", "", path.read_text(encoding="utf-8"), flags=re.S)
    links = [m for m in re.findall(r"\]\(([^)\s]+)\)", text) if not re.match(r"(https?|mailto):|#", m)]
    assert not [m for m in links if not (path.parent / unquote(m.split("#")[0])).exists()]


def test_named_scripts_and_documents_exist():
    """scripts/..., docs/... and models/... as they are named in code, comments and documents."""
    named = re.compile(r"(?<![\w/.:-])(?:\.\./)*((?:scripts|docs|tests|src/texsynth|unreal)/[\w./-]*\w\.(?:py|md|cpp|jpg|png|ps1))\b")
    gone = {}
    for path in FILES:
        if path.suffix not in KINDS or path == Path(__file__):
            continue
        for m in named.findall(path.read_text(encoding="utf-8", errors="replace")):
            if not (ROOT / m).exists() and m not in PROPOSED:
                gone.setdefault(m, set()).add(name(path))
    assert not gone


def joined(tree, roots):
    """The paths that the code puts together from a root and constant parts: os.path.join(ROOT, "a", "b") and ROOT / "a" / "b"."""
    text = lambda n: n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "join" and n.args and getattr(n.args[0], "id", "") in roots:
            parts = []
            for a in n.args[1:]:
                if text(a) is None:
                    break
                parts.append(text(a))
            yield roots[n.args[0].id].joinpath(*parts), n.lineno
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and text(n.right) is not None:
            parts, left = [text(n.right)], n.left
            while isinstance(left, ast.BinOp) and isinstance(left.op, ast.Div) and text(left.right) is not None:
                parts.insert(0, text(left.right))
                left = left.left
            if getattr(left, "id", "") in roots:
                yield roots[left.id].joinpath(*parts), n.lineno


def test_paths_joined_in_code_exist():
    """A script that moves must still find the repository and what it opens there; what a run makes or fetches may be missing."""
    seen, gone, known = 0, [], {p.relative_to(ROOT).parts[0] for p in FILES}
    for path in (p for p in FILES if p.suffix == ".py"):
        tree, roots = ast.parse(path.read_text(encoding="utf-8")), {}
        for n in tree.body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("ROOT", "REPO"):
                at = Path(eval(compile(ast.Expression(n.value), str(path), "eval"), {"os": os, "Path": Path, "__file__": str(path)})).resolve()
                assert at == ROOT, f"{name(path)} takes {at} for the repository"
                roots[n.targets[0].id] = at
        for p, line in joined(tree, roots):
            p = Path(os.path.normpath(p))
            if p.is_relative_to(ROOT) and p != ROOT and p.relative_to(ROOT).parts[0] in known:
                seen += 1
                if not p.exists():
                    gone.append(f"{name(path)}:{line} {name(p)}")
    assert seen > 40 and not gone


def test_every_script_is_listed():
    text = (ROOT / "scripts" / "README.md").read_text(encoding="utf-8")
    folder, listed = None, set()
    for line in text.splitlines():
        if m := re.match(r"## (\w+)/", line):
            folder = m[1]
        elif m := re.match(r"\| `(\w+\.py)` \|", line):
            listed.add(f"{folder}/{m[1]}")
    assert listed == {p.relative_to(ROOT / "scripts").as_posix() for p in FILES if p.suffix == ".py" and "scripts" == p.relative_to(ROOT).parts[0]}
