"""
File:        src/steer/hooks.py
Stage:       3 – Hooks and sweep (also used by Stage 4 steered evaluation)
Purpose:     Activation steering: a context manager that registers a forward hook on
             model.model.layers[L] adding alpha * mean_norm_L * vector to the layer's output hidden
             states at selected token positions, and always removes the hook on exit.
Inputs:      model; unit vector [hidden] (vectors/{kind}_L{L}.pt); vectors/norms.json.
Outputs:     side effect on the forward pass while the context is active.
Used by:     src/eval/run_eval.py (via make_steer_factory), src/sweep/ab_sweep.py
Owner:       Both
Key invariants:
  - "Layer L" is the output of model.model.layers[L] (same as cache_acts.py; tested there).
  - alpha = 0 gives exactly the unsteered computation; no hook remains after the context exits,
    even if an exception is raised inside it.
  - Positions (prefill = the forward call over the whole prompt; decode = one-token calls):
      "all":            every position, every call.
      "from_last_user": prefill positions >= start[i] (first token of the final user message,
                        in left-padded batch coordinates), and every decode step.
      "generated_only": prefill: only the last prompt position (it produces the first generated
                        token); and every decode step.
How to verify:
  - pytest tests/test_hooks.py   (tiny random Qwen2 on CPU: alpha=0 exact, effect, removal, positions)
"""
import contextlib
import json

import torch

from src.common import io

VEC_DIR = io.REPO_ROOT / "vectors"
POSITIONS = ("all", "from_last_user", "generated_only")


@contextlib.contextmanager
def steering(model, vector: torch.Tensor, layer: int, alpha: float, positions: str = "from_last_user",
             starts: list = None, mean_norm: float = 1.0):
    """
    What:     Add alpha * mean_norm * vector to the output of model.model.layers[layer] while active.
    Why:      Contrastive Activation Addition (Rimsky et al., 2024; Turner et al., 2023).
    Args:
        model:     HF causal LM with .model.layers.
        vector:    unit direction, shape [hidden].
        layer:     decoder layer index L.
        alpha:     strength in units of the layer's mean residual norm (can be negative).
        positions: "all" | "from_last_user" | "generated_only" (see module docstring).
        starts:    per-row start index of the final user message (required for "from_last_user").
        mean_norm: mean ||h_L|| from vectors/norms.json.
    Returns:  context manager yielding None.
    Raises / side effects: registers a forward hook; ValueError on bad positions/starts.
    Example:  with steering(model, v, 16, 2.0, "all", mean_norm=40.0): model(**inputs)
    """
    if positions not in POSITIONS:
        raise ValueError(positions)
    if positions == "from_last_user" and starts is None:
        raise ValueError("from_last_user needs per-row start positions")
    p = next(model.parameters())
    add = (alpha * mean_norm * vector).to(device=p.device, dtype=p.dtype)

    def hook(_mod, _inp, out):
        """Add the steering vector to the layer output at the selected positions."""
        h = out[0] if isinstance(out, tuple) else out  # tuple in transformers 4.46; tensor in some versions
        if alpha == 0:
            return out  # exactly unsteered (no arithmetic at all)
        T = h.shape[1]
        if T == 1 or positions == "all":
            # Decode step (one new token per row): always steered for all position modes.
            h = h + add
        else:
            # Prefill call: build a [B, T, 1] mask of positions to steer.
            idx = torch.arange(T, device=h.device)[None, :]
            if positions == "from_last_user":
                st = torch.as_tensor(starts, device=h.device)[:, None]
                mask = idx >= st
            else:  # generated_only: only the last prompt position
                mask = idx == T - 1
            h = h + mask[..., None].to(h.dtype) * add
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def load_vector(kind: str, layer: int, vector_seed=None) -> torch.Tensor:
    """
    What:     Load a saved unit vector.
    Why:      Steered conditions are specified by (kind, layer, seed).
    Args:
        kind: "naive" | "selective" | "random"; layer: L; vector_seed: random seed index (random only).
    Returns:  float32 tensor [hidden].
    Raises / side effects: FileNotFoundError if vectors.py has not been run.
    """
    name = f"random_s{vector_seed}" if kind == "random" else kind
    return torch.load(VEC_DIR / f"{name}_L{layer}.pt")


def raw_norms() -> dict:
    """
    What:     Raw (pre-normalisation) vector norms per kind and layer, including Stage 13 trace vectors.
    Why:      alpha_unit="raw_norm" multiplies alpha by the raw norm; trace vectors keep their norms in a
              separate file so the frozen Stage 2 file is never rewritten.
    Args:     none.  Returns: {kind: {str(layer): float}}.
    Raises / side effects: reads vectors/raw_norms.json (+ vectors/raw_norms_trace.json if present).
    """
    out = json.loads((VEC_DIR / "raw_norms.json").read_text())
    p = VEC_DIR / "raw_norms_trace.json"
    if p.exists():
        out.update(json.loads(p.read_text()))
    return out


def mean_norm(layer: int) -> float:
    """
    What:     Mean residual-stream norm at layer L (vectors/norms.json).
    Why:      Alpha is relative to the typical activation size of that layer.
    Args:
        layer: L.  Returns: float.  Raises / side effects: reads a file.
    """
    return json.loads((VEC_DIR / "norms.json").read_text())[str(layer)]


ALPHA_UNITS = ("mean_norm", "raw_norm")


def alpha_scale(kind: str, layer: int, unit: str = "mean_norm", norm_kind: str = None) -> float:
    """
    What:     The scale that multiplies alpha * unit_vector.
    Why:      Two conventions: "mean_norm" (brief: alpha in units of the layer's mean residual norm)
              and "raw_norm" (CAA convention: alpha x the raw mean-difference vector; random vectors
              use the selective vector's raw norm so the control stays norm-matched).
    Args:
        kind: "naive" | "selective" | "random" | "trace3b" | "trace7b"; layer: L; unit: one of ALPHA_UNITS;
        norm_kind: for random vectors, whose raw norm to match (default "selective"; Stage 13 random
                   controls use the trace vector's norm).
    Returns:  float.
    Raises / side effects: reads vectors/norms.json or vectors/raw_norms.json; ValueError on bad unit.
    Example:  alpha_scale("selective", 16, "raw_norm") -> ~0.2 ; alpha_scale("selective", 16) -> ~66.7
    """
    if unit == "mean_norm":
        return mean_norm(layer)
    if unit == "raw_norm":
        raw = raw_norms()
        return raw[(norm_kind or "selective") if kind == "random" else kind][str(layer)]
    raise ValueError(unit)


def make_steer_factory(model, spec: dict, cache: dict = None):
    """
    What:     Build a function starts -> steering context for a run_eval method spec.
    Why:      generate.generate_rows needs per-batch contexts (start positions differ per batch).
    Args:
        model: loaded model; spec: {"kind","layer","alpha","vector_seed","positions", optional "alpha_unit"};
        cache: optional dict to reuse loaded vectors.
    Returns:  callable(starts: list[int]) -> context manager.
    Raises / side effects: loads vector files.
    """
    cache = {} if cache is None else cache
    key = (spec["kind"], spec["layer"], spec["vector_seed"], spec.get("alpha_unit", "mean_norm"), spec.get("norm_kind"))
    if key not in cache:
        cache[key] = (load_vector(*key[:3]), alpha_scale(spec["kind"], spec["layer"], spec.get("alpha_unit", "mean_norm"),
                                                          spec.get("norm_kind")))
    vec, mn = cache[key]
    return lambda starts: steering(model, vec, spec["layer"], spec["alpha"],
                                   spec.get("positions") or "from_last_user", starts, mn)
