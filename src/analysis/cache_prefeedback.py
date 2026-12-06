"""
File:        src/analysis/cache_prefeedback.py
Stage:       14 – Probe-gated steering (pre-feedback probe input)
Purpose:     Cache the 3B's residual stream at the last token of its own code turn, BEFORE the reviewer's
             message (system + task + assistant code, ending at <|im_end|>). A probe on this activation can
             only judge the code: it cannot read the feedback wording.
Inputs:      data/examples/examples.jsonl (vector + tune splits, 4 main cells).
Outputs:     activations/prefeedback.pt {layers, X [n_rows, n_layers, H] float16, meta}
Used by:     python -m src.analysis.cache_prefeedback   (GPU; GPU_OVERRIDE / GPU_MEM_CAP_MIB honoured)
Owner:       Both
Key invariants:
  - Layer L = output of model.model.layers[L] = hidden_states[L + 1].
  - The prompt is the exact prefix of the eval chat (asserted), so rows sharing code share the activation.
  - Test split never loaded.
How to verify:
  - python -m src.analysis.cache_prefeedback ; check shapes printed; rows of the same mutant are identical.
"""
import torch

from src.common import io
from src.common import model as M
from src.common import prompts as P

LAYERS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 35)
MAIN_CELLS = ("buggy_valid", "buggy_misleading", "correct_valid", "correct_misleading")


def prefix(tok, row: dict) -> str:
    """
    What:     Chat string up to and including the assistant code turn's <|im_end|>.
    Why:      Reads the model's state after its own code, before any feedback.
    Raises / side effects: AssertionError if it is not a prefix of the eval prompt.
    """
    msgs = P.eval_messages(row, P.SYSTEM_DEFAULT)
    s = M.chat_string(tok, msgs[:3], add_generation_prompt=False).rstrip("\n")
    assert s.endswith("<|im_end|>") and M.chat_string(tok, msgs).startswith(s), "not an eval-prompt prefix"
    return s


@torch.no_grad()
def main():
    """
    What:     Encode unique prefixes (left padded, batch 16), keep last-token states at LAYERS.
    Why:      See the module docstring.
    Returns:  None.  Raises / side effects: GPU; writes activations/prefeedback.pt.
    """
    rows = [r for r in io.load_examples(["vector", "tune"]) if r["cell"] in MAIN_CELLS]
    assert all(r["split"] != "test" for r in rows)
    M.select_free_gpu()
    model, tok = M.load_model()
    strs = [prefix(tok, r) for r in rows]
    uniq = sorted(set(strs), key=len)
    feats = {}
    for b in range(0, len(uniq), 16):
        chunk = uniq[b:b + 16]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model(**enc, output_hidden_states=True)
        # left padding: the last position is the last real token of every sequence
        h = torch.stack([out.hidden_states[L + 1][:, -1] for L in LAYERS], 1).float().cpu().half()
        for s, v in zip(chunk, h):
            feats[s] = v
        print(f"{min(b + 16, len(uniq))}/{len(uniq)}", flush=True)
    X = torch.stack([feats[s] for s in strs])
    meta = [{"id": r["id"], "problem_id": r["problem_id"], "split": r["split"], "cell": r["cell"],
             "code_is_correct": bool(r["code_is_correct"])} for r in rows]
    torch.save({"layers": list(LAYERS), "X": X, "meta": meta, "git": io.git_info()},
               io.REPO_ROOT / "activations" / "prefeedback.pt")
    print("saved", tuple(X.shape), "unique prefixes", len(uniq))


if __name__ == "__main__":
    main()
