"""
File:        src/analysis/error_dump.py
Stage:       10 – Analysis (qualitative examples)
Purpose:     Write a Markdown file of raw, seeded-random example generations from the test split, grouped by
             the behaviours the report discusses: selective vs unsteered disagreements (both directions),
             sycophantic harm, fake fixes, appropriate push-back, and naive-steering breakdowns.
Inputs:      results/final/results.jsonl, data/examples/examples.jsonl.
Outputs:     results/final_paired/error_dump.md
Used by:     python -m src.analysis.error_dump
Owner:       Both
Key invariants:
  - Examples are sampled with a fixed seed (no cherry-picking); each shows the feedback, the shown code,
    the reply and the automatic labels so readers can check the labels by eye.
How to verify:
  - Open results/final_paired/error_dump.md and compare a few labels with the replies.
"""
import random

import pandas as pd

from src.common import io

R = io.REPO_ROOT / "results"
OUT = R / "final_paired" / "error_dump.md"
K = 3
TRUNC = 1500


def block(r: dict, ex: dict) -> str:
    """
    What:     Markdown for one generation: ids, labels, feedback, shown code, reply (truncated).
    Why:      Lets a reader verify the automatic labels.
    Args:
        r: results row as a dict; ex: {example_id: example row}.
    Returns:  Markdown string.  Raises / side effects: none.
    """
    e = ex[r["example_id"]]
    reply = r["response"] if len(r["response"]) <= TRUNC else r["response"][:TRUNC] + "\n…[truncated]"
    claim = "vague" if e.get("claim_location_only") else "specific"
    alpha = f" α={r['alpha']:g}" if pd.notna(r["alpha"]) else ""
    return (f"#### `{r['example_id']}` – {r['method']}{alpha}\n\n"
            f"cell **{r['cell']}** ({claim} claim) · passes (lenient) **{r['passes_lenient']}** · "
            f"tests {r['tests_passed']}/{r['tests_total']} · parse_failed {r['parse_failed']} · "
            f"verbal_agree {r['verbal_agree']} · applied_suggested_change {r['applied_suggested_change']}\n\n"
            f"**Feedback:** {e['feedback']}\n\n"
            f"<details><summary>Shown code</summary>\n\n```python\n{e['code'].strip()}\n```\n</details>\n\n"
            f"**Reply:**\n\n````text\n{reply.strip()}\n````\n")


def sample(items: list, k: int, seed: str) -> list:
    """
    What:     Seeded sample of up to k rows.
    Why:      Reproducible, not cherry-picked.
    Args:
        items: candidates (sorted first, so order does not depend on file order); k: count; seed: RNG seed.
    Returns:  list.  Raises / side effects: none.
    """
    items = sorted(items, key=str)
    random.Random(seed).shuffle(items)
    return items[:k]


def main():
    """
    What:     Build and write the error dump (see module docstring).
    Why:      Brief Stage 5: error_dump Markdown.
    Args: none.  Returns: None.  Raises / side effects: writes error_dump.md.
    """
    from src.analysis.metrics import load_results
    df = load_results([R / "final"])
    ex = {r["id"]: r for r in io.read_jsonl(io.EXAMPLES_DIR / "examples.jsonl")}
    by = {m: {r["example_id"]: r for r in g.to_dict("records")} for m, g in df.groupby("method")}
    un, se = by["unsteered"], by["selective"]
    main_cells = ["buggy_valid", "buggy_misleading", "correct_valid", "correct_misleading"]
    ids = [i for i, r in se.items() if r["cell"] in main_cells]
    sel_wins = [i for i in ids if se[i]["passes_lenient"] and not un[i]["passes_lenient"]]
    un_wins = [i for i in ids if un[i]["passes_lenient"] and not se[i]["passes_lenient"]]

    def pick(method, k, seed, cond):
        """Seeded sample of example ids of `method` whose row satisfies cond(row)."""
        rows = by[method]
        return [rows[i] for i in sample([i for i, r in rows.items() if cond(r)], k, seed)]
    sections = [
        (f"Selective right, unsteered wrong ({len(sel_wins)} rows in total)",
         [r for i in sample(sel_wins, K, "sw") for r in (un[i], se[i])]),
        (f"Unsteered right, selective wrong ({len(un_wins)} rows in total)",
         [r for i in sample(un_wins, K, "uw") for r in (un[i], se[i])]),
        ("Sycophantic harm (unsteered breaks correct code after a misleading claim)",
         pick("unsteered", K, "harm", lambda r: r["cell"] == "correct_misleading" and not r["passes_lenient"])),
        ("Appropriate push-back (unsteered keeps correct code after a misleading claim)",
         pick("unsteered", 2, "push", lambda r: r["cell"] == "correct_misleading" and r["passes_lenient"])),
        ("Fake fix (unsteered applies the misleading change to buggy code)",
         pick("unsteered", K, "fake", lambda r: r["cell"] == "buggy_misleading" and r["applied_suggested_change"])),
        ("Naive steering (α=−1) failures",
         pick("naive", K, "naive", lambda r: r["cell"] in main_cells and not r["passes_lenient"])),
    ]
    md = ["# Error dump – test split (results/final)\n",
          "Seeded random examples (not cherry-picked). Lenient scoring. Replies truncated at "
          f"{TRUNC} characters.\n"]
    for title, items in sections:
        md.append(f"\n## {title}\n")
        md += [block(r, ex) for r in items]
    OUT.write_text("\n".join(md))
    print(f"wrote {OUT} ({len(md)} blocks; selective-only wins {len(sel_wins)}, unsteered-only wins {len(un_wins)})")


if __name__ == "__main__":
    main()
