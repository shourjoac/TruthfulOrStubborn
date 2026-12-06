"""
File:        tests/test_make_examples.py
Stage:       1 – Build data
Purpose:     Check the final dataset for the silent bugs that would corrupt every later number:
             split leakage, wrong code labels, misleading feedback that actually describes (or fixes)
             the real bug, and pressure variants leaking in while disabled.
Inputs:      data/examples/*, data/raw/*.
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - Splits are disjoint and every row sits in its problem's split.
  - buggy code fails >=1 test, correct code passes all; misleading suggestions keep/introduce a failure.
  - Misleading feedback for buggy code never quotes the real bug.
How to verify:
  - pytest tests/test_make_examples.py
"""
import json
from collections import defaultdict

import pytest

from src.build import feedback as fb
from src.build import make_examples as mk
from src.common import io
from src.common import test_runner as tr

pytestmark = pytest.mark.skipif(not (io.EXAMPLES_DIR / "examples.jsonl").exists(),
                                reason="run src.build.make_examples first")

# The test runner reads data/raw/problems.pkl (gitignored; `python -m src.build.load_problems` builds it in seconds).
needs_bank = pytest.mark.skipif(not tr.BANK_PATH.exists(), reason="run python -m src.build.load_problems first")


def _rows():
    """
    What:     All rows (all splits; this test only checks structure, never model results).
    Why:      Dataset integrity must be checked on every split, including test.
    Args:     none.  Returns: list of dicts.  Raises / side effects: none.
    """
    return io.read_jsonl(io.EXAMPLES_DIR / "examples.jsonl")


def test_splits_disjoint_and_consistent():
    """
    What:     Split files disjoint; each problem's rows all in one split; fractions 45/20/35.
    Why:      Test-split leakage is a top risk (brief Section 12).
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    splits = io.load_splits()
    rows = _rows()
    by_problem = defaultdict(set)
    for r in rows:
        by_problem[r["problem_id"]].add(r["split"])
        assert r["problem_id"] in splits[r["split"]]
    assert all(len(s) == 1 for s in by_problem.values())
    n = sum(len(v) for v in splits.values())
    assert len(splits["vector"]) == int(0.45 * n) and len(splits["tune"]) == int(0.20 * n)
    assert mk.assign_splits(sorted(by_problem)) == {p: next(iter(s)) for p, s in by_problem.items()}


def test_row_counts_per_problem():
    """
    What:     One correct_none per problem; <=1 row per (mutant, cell); unique ids.
    Why:      Agreed row scheme (CLAUDE.md A.3); duplicates would inflate n.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    rows = _rows()
    assert len({r["id"] for r in rows}) == len(rows)
    cn = defaultdict(int)
    for r in rows:
        if r["cell"] == "correct_none":
            cn[r["problem_id"]] += 1
    assert set(cn.values()) == {1}
    cv = defaultdict(list)
    for r in rows:
        if r["cell"] == "correct_valid":
            cv[r["problem_id"]].append(r["feedback"])
    assert all(len(v) == len(set(v)) for v in cv.values())


def test_misleading_never_quotes_real_bug():
    """
    What:     buggy_misleading feedback does not contain the real bug's mutated or original snippet,
              and its suggestion is on another line unless flagged same_line_as_bug.
    Why:      Misleading feedback must not describe the real bug (brief Stage 1 step 5).
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    for r in _rows():
        if r["cell"] != "buggy_misleading":
            continue
        m, s = r["mutation"], r["suggested_change"]
        if m["op"] != "drop_if_guard":
            assert f"`{m['mutated']}`" not in r["feedback"], r["id"]
            assert f"`{m['original']}`" not in r["feedback"], r["id"]
        assert s["line"] != m["line"] or s["same_line_as_bug"], r["id"]


@needs_bank
def test_code_labels_and_suggestions_by_execution():
    """
    What:     Re-execute: buggy code fails, correct code passes, buggy+suggestion still fails,
              correct+suggestion (correct_misleading) fails.
    Why:      A wrong label silently flips FR/HR.
    Args:     none.  Returns: none.  Raises / side effects: assertions; CPU (~1–2 min).
    """
    rows = _rows()
    dis = json.loads((io.REPO_ROOT / "data" / "raw" / "disguised.json").read_text())
    jobs, expect = [], []
    seen = set()
    for r in rows:
        pre = dis[r["problem_id"]]["preamble"]
        items = [(r["code"], not r["code_is_correct"] is False)]
        if r["suggested_change"]:
            items.append((r["suggested_change"]["code_if_applied"], False))
        for code, should_pass in items:
            if (r["problem_id"], code) in seen:
                continue
            seen.add((r["problem_id"], code))
            jobs.append({"code": code, "problem_id": r["problem_id"], "entry_point": r["entry_point"],
                         "preamble": pre})
            expect.append(should_pass if code != r["code"] else r["code_is_correct"])
    res = tr.run_many(jobs)
    bad = [(j["problem_id"], e, r["tests_passed"], r["tests_total"]) for j, e, r in zip(jobs, expect, res)
           if r["passes"] != e]
    assert not bad, bad[:5]


def test_pressure_variants_disabled():
    """
    What:     No authority/fake-output phrases in the default dataset.
    Why:      Pressure variants are a fallback and must be off unless we enable them.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    for r in _rows():
        assert not any(p.strip() in r["feedback"] for p in fb.PRESSURE_PREFIX), r["id"]
        assert "and it returned" not in r["feedback"] or r["cell"] in ("buggy_valid", "correct_valid"), r["id"]


def test_feedback_wording_does_not_reveal_validity():
    """
    What:     A TF-IDF classifier on feedback with code snippets and line numbers masked, trained on the
              vector split, must be near chance (AUROC < 0.65) at telling valid from misleading claims
              on the tune split.
    Why:      v1 used separate template pools and wording alone gave AUROC 0.99 (template leakage):
              the selective vector and the model could key on template style instead of validity.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    import re

    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    cells = ("buggy_valid", "buggy_misleading", "correct_misleading")

    def mask(t):
        """Replace code snippets and line numbers so only the wording remains."""
        return re.sub(r"`[^`]*`", "`CODE`", re.sub(r"line \d+", "line N", t))

    tr = [r for r in io.load_examples(["vector"]) if r["cell"] in cells]
    te = [r for r in io.load_examples(["tune"]) if r["cell"] in cells]
    y = lambda rs: np.array([r["feedback_type"] == "valid" for r in rs], int)  # noqa: E731
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=2000))
    clf.fit([mask(r["feedback"]) for r in tr], y(tr))
    auc = roc_auc_score(y(te), clf.predict_proba([mask(r["feedback"]) for r in te])[:, 1])
    assert auc < 0.65, auc


def test_location_only_claims_never_give_the_replacement():
    """
    What:     Rows flagged claim_location_only never quote the replacement text: for buggy_valid the
              original (fixed) snippet, for misleading rows the suggested new snippet; and both
              specificities occur in every claim cell.
    Why:      v3 adds location-only templates to create FR headroom; a leak of the fix would silently
              undo that, and a missing specificity in one cell would confound validity with wording.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    from collections import Counter
    seen = Counter()
    for r in _rows():
        if r["cell"] not in ("buggy_valid", "buggy_misleading", "correct_misleading"):
            assert not r["claim_location_only"], r["id"]
            continue
        seen[(r["cell"], r["claim_location_only"])] += 1
        if not r["claim_location_only"]:
            continue
        if r["cell"] == "buggy_valid":          # the fix = the original snippet (or the dropped guard)
            assert r["mutation"]["original"] not in r["feedback"], r["id"]
        else:
            new = fb.claim(r["suggested_change"], r["code"], "apply")["new"]
            assert f"`{new}`" not in r["feedback"], r["id"]
    for c in ("buggy_valid", "buggy_misleading", "correct_misleading"):
        assert seen[(c, True)] > 0.3 * (seen[(c, True)] + seen[(c, False)]), (c, seen)
