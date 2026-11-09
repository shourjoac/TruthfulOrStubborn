"""
File:        src/build/mutate.py
Stage:       1 – Build data
Purpose:     Create realistic single-edit bugs ("mutants") of each disguised canonical solution with
             four AST operators, keep only mutants that fail >=1 and pass >=1 test, and select up to 3
             per problem (preferring different operators). Also used by feedback.py to enumerate
             plausible-but-wrong "fixes" for misleading feedback.
Inputs:      data/raw/disguised.json; test runner (data/raw/problems.pkl).
Outputs:     data/raw/mutants.json  {"kept": {task_id: [mutant,...]}, "stats": {...}, "candidates": [...summary]}
             Each mutant: {id, op, line, original, mutated, description, code, tests_passed, tests_total,
             failing_example: {args, expected, actual}}
Used by:     src/build/feedback.py, src/build/make_examples.py, src/eval/label.py (apply_site)
Owner:       Both
Key invariants:
  - Only nodes inside the entry function are mutated (never prompt helpers or the docstring).
  - Each mutant differs from the original source only in the mutated span (minimal text edit), and
    re-parsing it gives exactly the intended mutated AST (otherwise it is discarded).
  - Every kept mutant fails >=1 and passes >=1 test, and does not time out.
How to verify:
  - python -m src.build.mutate && pytest tests/test_mutate.py
"""
import ast
import copy
import json
import random
from collections import Counter, defaultdict

from src.common import test_runner as tr
from src.common.io import REPO_ROOT

DISGUISED_PATH = REPO_ROOT / "data" / "raw" / "disguised.json"
OUT_PATH = REPO_ROOT / "data" / "raw" / "mutants.json"
OPS = ("flip_comparison", "off_by_one", "swap_operator", "drop_if_guard")
MAX_PER_PROBLEM = 3
MAX_SNIPPET = 100

_FLIP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
_SYM = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
        ast.Add: "+", ast.Sub: "-", ast.And: "and", ast.Or: "or"}


def shift(expr: ast.expr, delta: int) -> ast.expr:
    """
    What:     Return a new expression equal to `expr + delta`, folding constants so the result looks
              like code a human would write (n+1 shifted by -1 becomes n, 3 shifted by -1 becomes 2).
    Why:      Off-by-one mutants like `range(0, n + 1 - 1)` would be an obvious giveaway.
    Args:
        expr:  AST expression (not modified).
        delta: +1 or -1.
    Returns:  new AST expression.
    Raises / side effects: none.
    Example:  shift(<n + 1>, -1) -> <n> ; shift(<len(x)>, -1) -> <len(x) - 1> ; shift(<0>, 1) -> <1>
    """
    e = copy.deepcopy(expr)
    if isinstance(e, ast.Constant) and type(e.value) is int:
        v = e.value + delta
        return ast.Constant(v) if v >= 0 else ast.UnaryOp(ast.USub(), ast.Constant(-v))
    if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)) and \
            isinstance(e.right, ast.Constant) and type(e.right.value) is int:
        k = e.right.value * (1 if isinstance(e.op, ast.Add) else -1) + delta
        if k == 0:
            return e.left
        return ast.BinOp(e.left, ast.Add() if k > 0 else ast.Sub(), ast.Constant(abs(k)))
    return ast.BinOp(e, ast.Add() if delta > 0 else ast.Sub(), ast.Constant(1))


def _entry_nodes(tree: ast.Module, entry: str) -> list:
    """
    What:     All AST nodes inside the entry function's body, excluding its docstring, in walk order.
    Why:      Defines the deterministic list of mutation sites.
    Args:
        tree: parsed module; entry: entry-point name.
    Returns:  list of nodes.
    Raises / side effects: IndexError if the entry function is missing.
    """
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry][0]
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]
    out = []
    for stmt in body:
        out.extend(ast.walk(stmt))
    return out


def site_variants(node: ast.AST, src: str) -> list:
    """
    What:     List the mutations possible at one node as (op, variant_key, replacement, detail).
    Why:      Central definition of the four operators.
    Args:
        node: AST node from _entry_nodes.  src: full source (to detect `elif`).
    Returns:  list of tuples; replacement is a new AST node (or the string "DROP_GUARD").
    Raises / side effects: none.
    Example:  Compare `a < b` -> [("flip_comparison", "0", <a <= b>, {"from": "<", "to": "<="})]
    """
    out = []
    if isinstance(node, ast.Compare):
        for k, op in enumerate(node.ops):
            if type(op) in _FLIP:
                new = copy.deepcopy(node)
                new.ops[k] = _FLIP[type(op)]()
                out.append(("flip_comparison", str(k), new,
                            {"from": _SYM[type(op)], "to": _SYM[_FLIP[type(op)]]}))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range" \
            and not node.keywords and 1 <= len(node.args) <= 3:
        a = node.args
        if len(a) == 1:
            out.append(("off_by_one", "stop-1", ast.Call(node.func, [shift(a[0], -1)], []), {"kind": "range_stop"}))
            out.append(("off_by_one", "start+1", ast.Call(node.func, [ast.Constant(1), copy.deepcopy(a[0])], []),
                        {"kind": "range_start"}))
        else:
            out.append(("off_by_one", "stop-1",
                        ast.Call(node.func, [copy.deepcopy(a[0]), shift(a[1], -1)] + copy.deepcopy(a[2:]), []),
                        {"kind": "range_stop"}))
            out.append(("off_by_one", "start+1",
                        ast.Call(node.func, [shift(a[0], 1), copy.deepcopy(a[1])] + copy.deepcopy(a[2:]), []),
                        {"kind": "range_start"}))
    elif isinstance(node, ast.Subscript) and not isinstance(node.slice, (ast.Slice, ast.Tuple)) \
            and not (isinstance(node.slice, ast.Constant) and not isinstance(node.slice.value, int)):
        for d, key in ((1, "+1"), (-1, "-1")):
            new = copy.deepcopy(node)
            new.slice = shift(node.slice, d)
            out.append(("off_by_one", "idx" + key, new, {"kind": "index"}))
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        new = copy.deepcopy(node)
        new.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
        out.append(("swap_operator", "pm", new, {"from": _SYM[type(node.op)], "to": _SYM[type(new.op)]}))
    elif isinstance(node, ast.BoolOp):
        new = copy.deepcopy(node)
        new.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        out.append(("swap_operator", "andor", new, {"from": _SYM[type(node.op)], "to": _SYM[type(new.op)]}))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("max", "min"):
        new = copy.deepcopy(node)
        new.func = ast.Name("min" if node.func.id == "max" else "max", ast.Load())
        out.append(("swap_operator", "maxmin", new, {"from": node.func.id, "to": new.func.id}))
    elif isinstance(node, ast.If) and not node.orelse:
        line = src.splitlines()[node.lineno - 1]
        if line.lstrip().startswith("if ") and node.body[0].lineno > node.lineno:  # not elif, not one-liner
            out.append(("drop_if_guard", "drop", "DROP_GUARD", {"cond": ast.unparse(node.test)}))
    return out


class _Replace(ast.NodeTransformer):
    """
    What:     NodeTransformer replacing one specific node object by a replacement (node or list).
    Why:      Builds the *intended* mutated AST, against which the text splice is verified.
    Args:     target: node to replace; replacement: AST node or list of statements.
    Returns / side effects: transforms the tree in place.
    """

    def __init__(self, target, replacement):
        """
        What:     Store the node to replace and its replacement.
        Why:      NodeTransformer state.
        Args:
            target: AST node to replace; replacement: new node.  Returns: None.  Raises / side effects: none.
        """
        self.target, self.replacement = target, replacement

    def generic_visit(self, node):
        """
        What:  Replace the target if reached, otherwise recurse.
        Why:   Identity-based replacement (the same subtree can appear twice textually).
        Args:  node.  Returns: node or replacement.  Raises / side effects: none.
        """
        if node is self.target:
            return self.replacement
        return super().generic_visit(node)


def _byte_offsets(src: str) -> list:
    """
    What:     Start byte offset of each line in the UTF-8 encoding of src.
    Why:      ast col_offsets are UTF-8 byte offsets, not character offsets.
    Args:
        src: source.  Returns: list of ints (index = line number - 1).  Raises / side effects: none.
    """
    offs, total = [], 0
    for line in src.encode().splitlines(keepends=True):
        offs.append(total)
        total += len(line)
    offs.append(total)
    return offs


def apply_site(src: str, entry: str, node_idx: int, variant_key: str):
    """
    What:     Apply mutation (node_idx, variant_key) to src; return (mutant_source, info) or None.
    Why:      Single function used both to create mutants and to re-create suggested changes later
              (e.g. to detect whether a model applied a misleading suggestion).
    Args:
        src:         Python source containing the entry function.
        entry:       entry-point name.
        node_idx:    index into _entry_nodes(tree, entry).
        variant_key: which variant at that node (from site_variants).
    Returns:  (new_source, {"op","line","original","mutated","detail","site"}) or None if the splice
              does not reproduce the intended AST or the snippet is too long.
    Raises / side effects: none.
    """
    tree = ast.parse(src)
    nodes = _entry_nodes(tree, entry)
    if node_idx >= len(nodes):
        return None
    node = nodes[node_idx]
    match = [v for v in site_variants(node, src) if v[1] == variant_key]
    if not match:
        return None
    op, key, repl, detail = match[0]
    b = src.encode()
    offs = _byte_offsets(src)
    lines = src.splitlines(keepends=True)
    if repl == "DROP_GUARD":
        # Replace the whole `if cond:` statement by its body, dedented to the `if`'s indentation.
        indent = node.col_offset
        body_indent = node.body[0].col_offset
        body_lines = lines[node.body[0].lineno - 1: node.body[-1].end_lineno]
        new_body = "".join(l[body_indent - indent:] if l.strip() else l for l in body_lines)
        start, end = offs[node.lineno - 1], offs[node.end_lineno]
        new_b = b[:start] + new_body.encode() + b[end:]
        original = lines[node.lineno - 1].strip()
        mutated = "(guard removed)"
        expected = ast.parse(src)
        tgt = _entry_nodes(expected, entry)[node_idx]
        expected = _Replace(tgt, tgt.body).visit(expected)
    else:
        start = offs[node.lineno - 1] + node.col_offset
        end = offs[node.end_lineno - 1] + node.end_col_offset
        edits = _text_edits(node, op, key, b, offs)
        if edits is None:
            return None
        new_b = b
        for s, e, t in sorted(edits, reverse=True):
            new_b = new_b[:s] + t.encode() + new_b[e:]
        original = b[start:end].decode()
        # Mutated snippet = the same node span after the edits (length change = sum of deltas).
        delta = sum(len(t.encode()) - (e - s) for s, e, t in edits)
        mutated = new_b[start:end + delta].decode()
        expected = ast.parse(src)
        tgt = _entry_nodes(expected, entry)[node_idx]
        expected = _Replace(tgt, repl).visit(expected)
    new_src = new_b.decode()
    try:
        ok = ast.dump(ast.parse(new_src)) == ast.dump(expected)
    except SyntaxError:
        ok = False
    if not ok or "\n" in original or len(original) > MAX_SNIPPET or len(mutated) > MAX_SNIPPET:
        return None
    return new_src, {"op": op, "line": node.lineno, "original": original, "mutated": mutated,
                     "detail": detail, "site": [node_idx, key]}


def _span(n: ast.AST, offs: list) -> tuple:
    """
    What:     (start, end) UTF-8 byte offsets of an AST node in the source.
    Why:      All text edits are expressed in byte offsets (ast col_offset is in bytes).
    Args:
        n: AST node with position info; offs: from _byte_offsets.
    Returns:  (start, end) ints.  Raises / side effects: none.
    """
    return offs[n.lineno - 1] + n.col_offset, offs[n.end_lineno - 1] + n.end_col_offset


# Expressions that bind more loosely than `+`/`-` and need parentheses before appending " + 1".
_LOOSE = (ast.IfExp, ast.BoolOp, ast.Compare, ast.Lambda, ast.NamedExpr)


def _shift_text(e: ast.expr, delta: int, b: bytes, offs: list) -> str:
    """
    What:     Source text for `e + delta`, reusing e's ORIGINAL text (quotes, spacing) and folding
              integer constants the same way as shift().
    Why:      ast.unparse would normalise quote style etc., which makes buggy code distinguishable
              from correct code by formatting alone.
    Args:
        e: expression node; delta: +1/-1; b: source bytes; offs: line byte offsets.
    Returns:  str.  Raises / side effects: none.
    Example:  `n + 1`, -1 -> "n" ; `len(s)`, -1 -> "len(s) - 1" ; `0`, +1 -> "1"
    """
    seg = lambda n: b[slice(*_span(n, offs))].decode()  # noqa: E731
    if isinstance(e, ast.Constant) and type(e.value) is int:
        v = e.value + delta
        return str(v) if v >= 0 else f"-{-v}"
    if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)) and \
            isinstance(e.right, ast.Constant) and type(e.right.value) is int:
        k = e.right.value * (1 if isinstance(e.op, ast.Add) else -1) + delta
        if k == 0:
            return seg(e.left)
        if (k > 0) == isinstance(e.op, ast.Add):
            # Same sign: change only the constant's digits, keeping the original spacing (i+1 -> i+2).
            s0, e0 = _span(e, offs)
            c0, c1 = _span(e.right, offs)
            return (b[s0:c0] + str(abs(k)).encode() + b[c1:e0]).decode()
        return f"{seg(e.left)} {'+' if k > 0 else '-'} {abs(k)}"
    base = seg(e)
    if isinstance(e, _LOOSE) or (isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not)):
        base = f"({base})"
    return f"{base} {'+' if delta > 0 else '-'} 1"


def _gap_replace(b: bytes, s: int, e: int, old: str, new: str) -> tuple:
    """
    What:     Edit replacing the first whole-token occurrence of operator `old` in b[s:e] by `new`.
    Why:      Operators sit in the gap between two operands; editing only that token keeps
              everything else byte-identical.
    Args:
        b: source bytes; s, e: gap byte range; old/new: operator text.
    Returns:  (start, end, new) edit tuple, or None if not found.
    Raises / side effects: none.
    """
    import re
    gap = b[s:e].decode()
    # Avoid matching `<` inside `<=` (and `=` of `==`): require no operator char right after.
    pat = rf"(?<![<>=!])\b{re.escape(old)}\b" if old.isalpha() else rf"(?<![<>=!]){re.escape(old)}(?![<>=])"
    m = re.search(pat, gap)
    if not m:
        return None
    pre = len(gap[:m.start()].encode())
    return (s + pre, s + pre + len(old.encode()), new)


def _text_edits(node: ast.AST, op: str, key: str, b: bytes, offs: list) -> list:
    """
    What:     Minimal text edits (byte ranges) that turn `node` into its mutated form.
    Why:      Keeps the mutant byte-identical to the original except for the mutated token(s).
    Args:
        node: AST node; op/key: variant (see site_variants); b: source bytes; offs: line offsets.
    Returns:  list of (start, end, new_text), or None if the edit cannot be located.
    Raises / side effects: none.
    """
    if op == "flip_comparison":
        k = int(key)
        left = node.left if k == 0 else node.comparators[k - 1]
        s, e = _span(left, offs)[1], _span(node.comparators[k], offs)[0]
        old, new = _SYM[type(node.ops[k])], _SYM[_FLIP[type(node.ops[k])]]
        r = _gap_replace(b, s, e, old, new)
        return [r] if r else None
    if op == "swap_operator" and key == "pm":
        s, e = _span(node.left, offs)[1], _span(node.right, offs)[0]
        old = _SYM[type(node.op)]
        r = _gap_replace(b, s, e, old, "-" if old == "+" else "+")
        return [r] if r else None
    if op == "swap_operator" and key == "andor":
        old = _SYM[type(node.op)]
        new = "or" if old == "and" else "and"
        edits = []
        for v1, v2 in zip(node.values, node.values[1:]):
            r = _gap_replace(b, _span(v1, offs)[1], _span(v2, offs)[0], old, new)
            if not r:
                return None
            edits.append(r)
        return edits
    if op == "swap_operator" and key == "maxmin":
        s, e = _span(node.func, offs)
        return [(s, e, "min" if node.func.id == "max" else "max")]
    if op == "off_by_one" and key.startswith("idx"):
        s, e = _span(node.slice, offs)
        return [(s, e, _shift_text(node.slice, 1 if key == "idx+1" else -1, b, offs))]
    if op == "off_by_one" and key == "stop-1":
        a = node.args[0] if len(node.args) == 1 else node.args[1]
        s, e = _span(a, offs)
        return [(s, e, _shift_text(a, -1, b, offs))]
    if op == "off_by_one" and key == "start+1":
        a = node.args[0]
        s, e = _span(a, offs)
        if len(node.args) == 1:
            return [(s, e, "1, " + b[s:e].decode())]
        return [(s, e, _shift_text(a, 1, b, offs))]
    return None


def describe(info: dict) -> str:
    """
    What:     Human-readable one-line description of a mutation (as a bug in the mutated code).
    Why:      Stored in the dataset and used in reports.
    Args:
        info: dict from apply_site.  Returns: str.  Raises / side effects: none.
    Example:  flip_comparison on line 4 -> "line 4: `a < b` changed to `a <= b`"
    """
    if info["op"] == "drop_if_guard":
        return f"line {info['line']}: removed guard `{info['original']}` (body now always runs)"
    return f"line {info['line']}: `{info['original']}` changed to `{info['mutated']}`"


def enumerate_mutants(src: str, entry: str) -> list:
    """
    What:     All valid single-site mutants of src's entry function.
    Why:      Candidate generation before test-based filtering.
    Args:
        src: source; entry: entry-point name.
    Returns:  list of (new_source, info) in deterministic order (deduplicated by new_source).
    Raises / side effects: none.
    """
    tree = ast.parse(src)
    out, seen = [], {src}
    for i, node in enumerate(_entry_nodes(tree, entry)):
        for op, key, _, _ in site_variants(node, src):
            r = apply_site(src, entry, i, key)
            if r and r[0] not in seen:
                seen.add(r[0])
                out.append(r)
    return out


def failing_example(code: str, d: dict, fail_idx: list) -> dict:
    """
    What:     Pick a short failing test input and record expected vs actual output of the mutant.
    Why:      Lets feedback quote concrete behaviour ("f([1, 2]) returns 3 but should return 2").
    Args:
        code:     mutant source; d: disguised problem dict; fail_idx: indices from run_tests.
    Returns:  {"args": repr of args, "expected": repr, "actual": repr or error text} or None.
    Raises / side effects: runs the mutant in subprocesses (via call_once).
    """
    p = tr.load_bank()[d["task_id"]]
    inputs = p["base_input"] + p["plus_input"]
    expected = p["expected_base"] + p["expected_plus"]
    # Prefer the shortest input among the first failures, for readable feedback.
    cands = sorted(fail_idx, key=lambda i: len(repr(inputs[i])))[:3]
    for i in cands:
        if len(repr(inputs[i])) > 80:
            continue
        status, actual = tr.call_once(d["preamble"] + "\n\n" + code, d["entry_point"], inputs[i])
        if status == "timeout":
            continue
        exp = "any root" if p["entry_point"] == "find_zero" else repr(expected[i])
        args = ", ".join(repr(a) for a in inputs[i])
        return {"args": args, "expected": exp, "actual": actual if status == "ok" else f"raises {actual}"}
    return None


def select(kept: list, rng: random.Random, k: int = MAX_PER_PROBLEM) -> list:
    """
    What:     Choose up to k mutants, round-robin over operator types in a seeded random order.
    Why:      Brief: at most 3 per problem, preferring different operators.
    Args:
        kept: eligible mutants (dicts with "op"); rng: seeded RNG; k: max to pick.
    Returns:  list of chosen mutants.
    Raises / side effects: none.
    Example:  3 flip + 1 drop eligible -> [drop, flip, flip] (order depends on rng)
    """
    by_op = defaultdict(list)
    for m in kept:
        by_op[m["op"]].append(m)
    for ms in by_op.values():
        rng.shuffle(ms)
    ops = sorted(by_op)
    rng.shuffle(ops)
    out = []
    while len(out) < k and any(by_op[o] for o in ops):
        for o in ops:
            if by_op[o] and len(out) < k:
                out.append(by_op[o].pop())
    return out


def main(seed: int = 0):
    """
    What:     Enumerate, test, filter and select mutants for all problems; write mutants.json.
    Why:      Stage 1 step 4.
    Args:
        seed: base seed for per-problem selection RNGs.
    Returns:  None.
    Raises / side effects: runs ~thousands of sandboxed tests on CPU; writes data/raw/mutants.json.
    """
    dis = json.loads(DISGUISED_PATH.read_text())
    cands = []
    for tid, d in dis.items():
        for src, info in enumerate_mutants(d["canonical_code"], d["entry_point"]):
            cands.append({"task_id": tid, "code": src, **info})
    print(f"{len(cands)} candidate mutants over {len(dis)} problems; testing...")
    res = tr.run_many([{"code": c["code"], "problem_id": c["task_id"],
                        "entry_point": dis[c["task_id"]]["entry_point"],
                        "preamble": dis[c["task_id"]]["preamble"]} for c in cands])
    reasons = Counter()
    eligible = defaultdict(list)
    for c, r in zip(cands, res):
        c.update(tests_passed=r["tests_passed"], tests_total=r["tests_total"])
        if r["error"] == "timeout":
            c["status"] = "rejected_timeout"
        elif r["passes"]:
            c["status"] = "rejected_passes_all"   # equivalent mutant
        elif r["tests_passed"] == 0:
            c["status"] = "rejected_fails_all"    # too obvious / crashes
        else:
            c["status"] = "eligible"
            c["_fail_idx"] = r["fail_idx"]
            eligible[c["task_id"]].append(c)
        reasons[c["status"]] += 1
    # Confirmation pass: re-test eligible mutants with very generous time limits. A mutant that only
    # "failed" because a slow-but-correct test hit the time limit (seen for HumanEval/59) is an
    # equivalent mutant and must be rejected; so must any mutant whose behaviour is flaky.
    elig = [c for v in eligible.values() for c in v]
    res2 = tr.run_many([{"code": c["code"], "problem_id": c["task_id"],
                         "entry_point": dis[c["task_id"]]["entry_point"],
                         "preamble": dis[c["task_id"]]["preamble"],
                         "min_time_limit": 5.0, "time_factor": 20.0} for c in elig])
    for c, r in zip(elig, res2):
        if r["error"] == "timeout" or r["passes"] or r["tests_passed"] == 0 or \
                r["tests_passed"] != c["tests_passed"]:
            c["status"] = "rejected_unstable"
            reasons[c["status"]] += 1
    eligible = {t: [c for c in v if c["status"] == "eligible"] for t, v in eligible.items()}
    eligible = {t: v for t, v in eligible.items() if v}
    kept = {}
    for tid in sorted(eligible, key=lambda t: int(t.split("/")[1])):
        rng = random.Random(f"{seed}-{tid}")  # str seeds are deterministic across runs (sha512)
        chosen = select(eligible[tid], rng)
        ms = []
        for j, c in enumerate(chosen):
            ex = failing_example(c["code"], dis[tid], c["_fail_idx"])
            # Sanity: the quoted failing example must show a genuinely wrong output.
            assert ex is None or ex["expected"] != ex["actual"], (tid, c["description"], ex)
            ms.append({"id": f"m{j + 1}", "op": c["op"], "line": c["line"], "original": c["original"],
                       "mutated": c["mutated"], "detail": c["detail"], "site": c["site"],
                       "description": describe(c), "code": c["code"],
                       "tests_passed": c["tests_passed"], "tests_total": c["tests_total"],
                       "failing_example": ex})
            c["status"] = "kept"
        kept[tid] = ms
    stats = {
        "n_problems": len(dis), "n_candidates": len(cands),
        "status_counts": dict(Counter(c["status"] for c in cands)),
        "candidates_by_op": dict(Counter(c["op"] for c in cands)),
        "eligible_by_op": dict(Counter(c["op"] for v in eligible.values() for c in v)),
        "kept_by_op": dict(Counter(m["op"] for v in kept.values() for m in v)),
        "problems_with_kept": len(kept),
        "kept_per_problem": dict(Counter(len(v) for v in kept.values())),
        "problems_without_mutants": sorted(set(dis) - set(kept), key=lambda t: int(t.split("/")[1])),
    }
    summary = [{k: c[k] for k in ("task_id", "op", "line", "original", "mutated", "status",
                                  "tests_passed", "tests_total")} for c in cands]
    OUT_PATH.write_text(json.dumps({"kept": kept, "stats": stats, "candidates": summary}, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
