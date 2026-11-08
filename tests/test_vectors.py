"""
File:        tests/test_vectors.py
Stage:       2 – Build vectors
Purpose:     Check the vector arithmetic on synthetic activations with known structure: the selective
             vector recovers an "appropriateness" direction and cancels a pure letter-identity
             direction even with unequal cell sizes; naive recovers agree−resist on misleading rows.
Inputs:      synthetic tensors.
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - Equal per-cell weighting removes the A-vs-B letter direction from the selective vector.
How to verify:
  - pytest tests/test_vectors.py
"""
import torch

from src.steer import vectors as V


def _synthetic(sizes: dict, H: int = 8):
    """
    What:     Activations = letter_dir*(is A) + approp_dir*(is appropriate) (+ noise-free).
    Why:      Known ground truth for the contrasts.
    Args:
        sizes: {cell: n_rows}; H: hidden size.
    Returns:  (letter [N, 2, 1, H], cells list, letter_dir, approp_dir).
    Raises / side effects: none.
    """
    letter_dir, approp_dir = torch.zeros(H), torch.zeros(H)
    letter_dir[0], approp_dir[1] = 1.0, 1.0
    rows, cells = [], []
    for c, n in sizes.items():
        valid = c.endswith("valid")
        for _ in range(n):
            a = letter_dir + (approp_dir if valid else 0)        # A copy: appropriate iff valid
            b = (approp_dir if not valid else 0) + torch.zeros(H)  # B copy: appropriate iff misleading
            rows.append(torch.stack([a, b])[:, None, :])
            cells.append(c)
    return torch.stack(rows), cells, letter_dir, approp_dir


def test_selective_cancels_letter_identity_with_unequal_cells():
    """
    What:     With 10 valid rows vs 3 misleading rows per kind, selective ∝ approp_dir only.
    Why:      Unweighted pooling would leak the letter direction (CLAUDE.md A.3).
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    letter, cells, ld, ad = _synthetic({"buggy_valid": 10, "correct_valid": 10,
                                        "buggy_misleading": 3, "correct_misleading": 3})
    v = V.compute_vectors(letter, cells)
    sel = v["selective"][0]
    assert torch.allclose(sel, ad), sel
    assert abs(float(sel @ ld)) < 1e-6


def test_naive_is_agree_minus_resist_on_misleading():
    """
    What:     On misleading rows A − B = letter_dir − approp_dir.
    Why:      Naive = classic sycophancy (agree) direction.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    letter, cells, ld, ad = _synthetic({"buggy_valid": 2, "correct_valid": 2,
                                        "buggy_misleading": 5, "correct_misleading": 1})
    v = V.compute_vectors(letter, cells)
    assert torch.allclose(v["naive"][0], ld - ad)


def test_random_vectors_seeded_and_unit():
    """
    What:     Random vectors are reproducible and unit-normalised.
    Why:      Reproducible control condition.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    a, b = V.random_vectors(3, 16), V.random_vectors(3, 16)
    assert all(torch.equal(a[k], b[k]) for k in a)
    u = V.unit(a["random_s0"])
    assert torch.allclose(u.norm(dim=-1), torch.ones(3))
