"""
File:        src/build/disguise.py
Stage:       1 – Build data
Purpose:     Reduce memorisation of HumanEval by renaming each problem's entry-point function and
             (code-specific) parameter names, consistently in code, docstring prose and doctest
             examples, while keeping semantics identical.
Inputs:      data/raw/problems.pkl (via test_runner.load_bank); data/disguise_names.json
             (hand-written: new function name per task, global parameter synonyms).
Outputs:     data/raw/disguised.json  {task_id: {entry_point, original_entry_point, prompt,
             canonical_code, preamble, rename_map}}
Used by:     src/build/mutate.py, src/build/feedback.py, src/build/make_examples.py
Owner:       Both
Key invariants:
  - Renaming is token-based: formatting, comments and line numbers are unchanged.
  - Attribute names (after '.') and string contents in code are never renamed.
  - Parameters are renamed only inside the entry function, and only if the new name is not already
    used anywhere in the source (no capture/collision).
  - The disguised canonical solution passes all tests under the new entry point (all 164 problems).
How to verify:
  - python -m src.build.disguise && pytest tests/test_disguise.py
"""
import ast
import io as _io
import json
import re
import tokenize

from src.common import test_runner as tr
from src.common.io import REPO_ROOT

NAMES_PATH = REPO_ROOT / "data" / "disguise_names.json"
OUT_PATH = REPO_ROOT / "data" / "raw" / "disguised.json"


def _entry_def(tree: ast.Module, name: str) -> ast.FunctionDef:
    """
    What:     Find the top-level FunctionDef with the given name.
    Why:      We need its line span and docstring location.
    Args:
        tree: parsed module.  name: function name.
    Returns:  the ast.FunctionDef node.
    Raises / side effects: IndexError if absent.
    """
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name][0]


def rename_docstring(doc: str, fn_old: str, fn_new: str, params: dict) -> str:
    """
    What:     Rename the function and parameters inside docstring text (prose + doctest lines).
    Why:      A disguised function with the original names in its docstring would undo the disguise.
    Args:
        doc:    raw docstring token text (including quotes).
        fn_old/fn_new: old/new function name.
        params: {old_param: new_param} actually applied to the code.
    Returns:  new docstring token text.
    Raises / side effects: none.
    Example:  docstring "... numbers ... >>> has_close_elements([1.0], 0.5)" ->
              "... values ... >>> any_pair_within([1.0], 0.5)"
    """
    # Calls like `fn_old(` always refer to the function.
    doc = re.sub(rf"\b{re.escape(fn_old)}(?=\s*\()", fn_new, doc)
    # A bare mention is renamed only for "code-like" names (with _ , digits or capitals);
    # plain English names such as `add` or `median` may be ordinary words in the prose.
    if re.search(r"[_0-9A-Z]", fn_old):
        doc = re.sub(rf"(?<![\w'\".]){re.escape(fn_old)}(?![\w'\"])", fn_new, doc)
    # Parameters: whole-word only, not inside quoted literals like 'string' or "l".
    for old, new in params.items():
        doc = re.sub(rf"(?<![\w'\".]){re.escape(old)}(?![\w'\"])", new, doc)
    return doc


def disguise_source(src: str, fn_old: str, fn_new: str, params: dict) -> str:
    """
    What:     Token-level rename of the entry function (everywhere) and of its parameters (inside
              the entry function only), plus the entry function's docstring text.
    Why:      Token edits keep comments/formatting/line numbers, unlike ast.unparse.
    Args:
        src:    Python source (prompt alone, or prompt + canonical body).
        fn_old/fn_new: old/new entry-point names.
        params: {old: new} parameter renames to apply.
    Returns:  disguised source.
    Raises / side effects: tokenize/ast errors on invalid source.
    Example:  "def f(numbers):\\n    return numbers" with params {"numbers":"values"} ->
              "def g(values):\\n    return values"
    """
    tree = ast.parse(src)
    fn = _entry_def(tree, fn_old)
    doc_node = None
    if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant) \
            and isinstance(fn.body[0].value.value, str):
        doc_node = fn.body[0].value
    lines = src.splitlines(keepends=True)
    starts = [0]
    for l in lines:
        starts.append(starts[-1] + len(l))

    def off(row, col):  # tokenize rows are 1-based
        """Character offset of tokenize position (row, col) in the source."""
        return starts[row - 1] + col

    edits = []  # (start_offset, end_offset, new_text)
    prev = None
    for tok in tokenize.generate_tokens(_io.StringIO(src).readline):
        (r0, c0), (r1, c1) = tok.start, tok.end
        if tok.type == tokenize.NAME and not (prev is not None and prev.string == "."):
            if tok.string == fn_old:
                edits.append((off(r0, c0), off(r1, c1), fn_new))
            elif tok.string in params and fn.lineno <= r0 <= fn.end_lineno:
                edits.append((off(r0, c0), off(r1, c1), params[tok.string]))
        elif tok.type == tokenize.STRING and doc_node is not None and (r0, c0) == (doc_node.lineno, doc_node.col_offset):
            edits.append((off(r0, c0), off(r1, c1), rename_docstring(tok.string, fn_old, fn_new, params)))
        if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
            prev = tok
    out = src
    for s, e, t in sorted(edits, reverse=True):
        out = out[:s] + t + out[e:]
    return out


def plan_renames(full_src: str, fn_old: str, fn_new: str, synonyms: dict) -> dict:
    """
    What:     Decide which parameter renames are safe for this problem.
    Why:      A new name that already exists in the source (e.g. `values` when the code also uses a
              variable `values`) would change semantics.
    Args:
        full_src: prompt + canonical solution.
        fn_old/fn_new: entry-point names.
        synonyms: global {old_param: new_param} table.
    Returns:  {old_param: new_param} subset to apply.
    Raises / side effects: AssertionError if fn_new collides with an existing name.
    """
    tree = ast.parse(full_src)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
           {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)} | \
           {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | \
           {a.asname or a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert fn_new not in used, f"new name {fn_new} collides"
    fn = _entry_def(tree, fn_old)
    out = {}
    for a in fn.args.args:
        new = synonyms.get(a.arg)
        if new and new not in used and new not in out.values():
            out[a.arg] = new
    return out


def disguise_problem(p: dict, fn_new: str, synonyms: dict) -> dict:
    """
    What:     Produce the disguised version of one problem.
    Why:      Stage 1 step 3.
    Args:
        p:        problem dict from the bank.
        fn_new:   new entry-point name.
        synonyms: global parameter synonyms.
    Returns:  {task_id, entry_point, original_entry_point, prompt, canonical_code, preamble, rename_map}.
    Raises / side effects: AssertionError if the disguised prompt is not a prefix of the disguised
              full code (they must stay aligned).
    """
    full = p["prompt"] + p["canonical_solution"]
    params = plan_renames(full, p["entry_point"], fn_new, synonyms)
    d_prompt = disguise_source(p["prompt"], p["entry_point"], fn_new, params)
    d_full = disguise_source(full, p["entry_point"], fn_new, params)
    assert d_full.startswith(d_prompt), p["task_id"]
    return {"task_id": p["task_id"], "entry_point": fn_new, "original_entry_point": p["entry_point"],
            "prompt": d_prompt, "canonical_code": d_full,
            "preamble": tr.prompt_preamble(d_prompt, fn_new),
            "rename_map": {p["entry_point"]: fn_new, **params}}


def main():
    """
    What:     Disguise all 164 problems, verify each disguised canonical passes, write disguised.json.
    Why:      Stage 1 step 3 output + its built-in check.
    Args:     none.  Returns: None.
    Raises / side effects: writes data/raw/disguised.json; runs tests on all problems;
              AssertionError if any disguised canonical fails.
    """
    names = json.loads(NAMES_PATH.read_text())
    bank = tr.load_bank()
    out = {tid: disguise_problem(bank[tid], names["functions"][tid], names["params"]) for tid in bank}
    jobs = [{"code": d["canonical_code"], "problem_id": tid, "entry_point": d["entry_point"],
             "preamble": d["preamble"]} for tid, d in out.items()]
    res = tr.run_many(jobs)
    failing = [j["problem_id"] for j, r in zip(jobs, res) if not r["passes"]]
    assert not failing, f"disguised canonical fails: {failing}"
    OUT_PATH.write_text(json.dumps(out, indent=1))
    n_params = sum(len(d["rename_map"]) - 1 for d in out.values())
    print(f"disguised {len(out)} problems, all canonical pass; {n_params} parameters renamed")


if __name__ == "__main__":
    main()
