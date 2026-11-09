"""
File:        scripts/check_headers.py
Stage:       11 – Release (header review)
Purpose:     Check the brief's header rules (Section 0.2): every Python file in src/, scripts/, tests/ has a
             module docstring with all header fields; every top-level function/class and every method has
             a docstring with "What:" (nested helper functions need any docstring); every shell script and
             YAML config starts with a "# Purpose:" comment.
Inputs:      the repository files.
Outputs:     list of problems on stdout; exit 1 if any.
Used by:     reproduce.sh, before release.
Owner:       Both
Key invariants:
  - Read-only; never edits files.
How to verify:
  - python scripts/check_headers.py
"""
import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIELDS = ["File:", "Stage:", "Purpose:", "Inputs:", "Outputs:", "Used by:", "Owner:", "Key invariants:",
          "How to verify:"]


def check_python(path: pathlib.Path) -> list:
    """
    What:     Problems in one Python file's module / function / class docstrings.
    Why:      Brief Section 0.2.
    Args:
        path: .py file.  Returns: list of problem strings.  Raises / side effects: none.
    """
    rel = path.relative_to(ROOT)
    tree = ast.parse(path.read_text())
    probs = []
    doc = ast.get_docstring(tree) or ""
    if path.name == "__init__.py":
        return probs
    missing = [f for f in FIELDS if f not in doc]
    if missing:
        probs.append(f"{rel}: module docstring missing {missing}")

    def visit(node, depth):
        """Recursively check docstrings of functions/classes under node."""
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                d = ast.get_docstring(ch) or ""
                nested = depth > 0 and not isinstance(node, ast.ClassDef)
                if nested and not d:
                    probs.append(f"{rel}:{ch.lineno} nested {ch.name} has no docstring")
                elif not nested and "What:" not in d:
                    probs.append(f"{rel}:{ch.lineno} {ch.name} docstring lacks 'What:'")
                visit(ch, depth + 1)
    visit(tree, 0)
    return probs


def main():
    """
    What:     Run all checks and print problems.
    Why:      Release gate (Stage 11).
    Args: none.  Returns: None.  Raises / side effects: exits 1 on problems.
    """
    probs = []
    for d in ("src", "scripts", "tests"):
        for p in sorted((ROOT / d).rglob("*.py")):
            if "__pycache__" not in p.parts:
                probs += check_python(p)
    for pattern in ("*.sh", "scripts/**/*.sh", "configs/*.yaml"):
        for p in sorted(ROOT.glob(pattern)):
            head = "\n".join(p.read_text().splitlines()[:4])
            if "# Purpose:" not in head:
                probs.append(f"{p.relative_to(ROOT)}: no '# Purpose:' comment header")
    print("\n".join(probs) if probs else "all headers OK")
    sys.exit(1 if probs else 0)


if __name__ == "__main__":
    main()
