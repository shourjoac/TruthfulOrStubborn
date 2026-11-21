"""
File:        src/common/model.py
Stage:       0 – Infrastructure (used by Stages 2–4)
Purpose:     Pick a free GPU, load the model + tokenizer in bf16, build chat-template strings,
             and run batched greedy generation with left padding and proper stop tokens.
Inputs:      Hugging Face model name (default Qwen/Qwen2.5-Coder-3B-Instruct).
Outputs:     (model, tokenizer) objects; generated strings.
Used by:     src/eval/generate.py, src/steer/cache_acts.py, src/sweep/ab_sweep.py, scripts/smoke_test.py
Owner:       Both
Key invariants:
  - CUDA_VISIBLE_DEVICES is set to ONE free GPU before torch initialises CUDA.
  - Tokenizer padding side is "left" (required for batched generation with decoder-only models).
  - Model config is checked against EXPECTED_ARCH so layer indices are never assumed blindly.
How to verify:
  - python scripts/smoke_test.py   (loads model on a free GPU, prints a completion and tokens/s)
"""
import os
import sys

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
# Verified from the HF config at load time (see check_arch); listed here so a model switch is explicit.
EXPECTED_ARCH = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": {"num_hidden_layers": 36, "hidden_size": 2048},
    "Qwen/Qwen2.5-Coder-7B-Instruct": {"num_hidden_layers": 28, "hidden_size": 3584},
}


def select_free_gpu(exclude: tuple = ()) -> dict:
    """
    What:     Run the free-GPU check and set CUDA_VISIBLE_DEVICES to that single GPU.
    Why:      Brief Section 0.1: only ever use a completely free GPU, checked right before launch.
              Must run BEFORE torch touches CUDA, otherwise the env var is ignored.
    Args:
        exclude: GPU indices to skip.
    Returns:  dict {index, name, uuid} of the chosen GPU.
    Raises / side effects: RuntimeError if no GPU is free; sets os.environ["CUDA_VISIBLE_DEVICES"].
    """
    if "torch" in sys.modules:
        import torch
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA already initialised; select_free_gpu must run first.")
    override = os.environ.get("GPU_OVERRIDE")
    if override is not None:
        # Explicit per-run user exception to the "completely free GPU" rule (e.g. 2026-11-08 noise check):
        # share a busy GPU only if it still has >= 10 GB free; recorded in meta.json as shared_gpu.
        import subprocess
        # Stage 13 (user, 2026-11-21): the launcher passes the memory this job needs plus 3 GB headroom
        # for the card's other users in GPU_MIN_FREE_MIB (per GPU); the default keeps the Stage 9 rule
        # (10 GB). GPU_OVERRIDE may list two GPUs ("3,4") for a model split across cards.
        min_free = int(os.environ.get("GPU_MIN_FREE_MIB", "10000"))
        rows = []
        for idx in override.split(","):
            out = subprocess.check_output(["nvidia-smi", "-i", idx, "--query-gpu=index,name,uuid,memory.used,memory.total",
                                           "--format=csv,noheader,nounits"], text=True).strip().split(", ")
            if int(out[4]) - int(out[3]) < min_free:
                raise RuntimeError(f"GPU_OVERRIDE={override}: GPU {idx} has less than {min_free} MiB free. Not launching.")
            rows.append(out)
        os.environ["CUDA_VISIBLE_DEVICES"] = override
        return {"index": override if "," in override else int(rows[0][0]), "name": rows[0][1],
                "uuid": ",".join(r[2] for r in rows), "shared_gpu": True,
                "memory_used_by_others_mib": [int(r[3]) for r in rows]}
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
    from pick_free_gpu import pick_free_gpu
    gpu = pick_free_gpu(exclude=exclude)
    if gpu is None:
        raise RuntimeError("No free GPU. Not launching (brief Section 0.1).")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu["index"])
    return gpu


def load_model(name: str = DEFAULT_MODEL, dtype: str = "bfloat16"):
    """
    What:     Load the causal LM and tokenizer onto the (single visible) GPU in eval mode.
    Why:      One place for model loading so every stage uses identical settings.
    Args:
        name:  HF model id.
        dtype: torch dtype name; bf16 per the brief.
    Returns:  (model, tokenizer). tokenizer.padding_side == "left".
    Raises / side effects: downloads weights to the HF cache on first use; allocates GPU memory;
              AssertionError if the architecture differs from EXPECTED_ARCH.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    caps = [int(c) for c in os.environ.get("GPU_MEM_CAP_MIB", "").split(",") if c]
    if caps and torch.cuda.is_available():
        # Shared GPU (Stage 13): hard-cap this process's allocator on each visible card so it can never take
        # memory the card's other users still have; exceeding the cap raises OOM in OUR process only.
        for d, cap in enumerate(caps):
            total = torch.cuda.get_device_properties(d).total_memory / 2**20
            torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), d)
    tok = AutoTokenizer.from_pretrained(name)
    # Left padding: in a batch, every prompt must END at the same position so that generation
    # (and "last token" reads) line up across rows.
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, dtype),
                                                 **_load_kwargs(caps, torch))
    model.eval()
    check_arch(model, name)
    return model, tok


def _load_kwargs(caps: list, torch) -> dict:
    """
    What:     from_pretrained placement kwargs: one GPU, or layers split over two capped GPUs.
    Why:      Stage 13: the 7B writer may not fit on any single shared card; accelerate splits its layers
              over two cards, keeping ~1.5 GB per card under each cap for activations.
    Args:
        caps: per-GPU memory caps in MiB (from GPU_MEM_CAP_MIB); torch module.
    Returns:  dict of kwargs.  Raises / side effects: none.
    """
    if not torch.cuda.is_available():
        return {"device_map": None}
    if len(caps) > 1:
        return {"device_map": "auto", "max_memory": {d: f"{max(1000, c - 1500)}MiB" for d, c in enumerate(caps)}}
    return {"device_map": {"": 0}}


def check_arch(model, name: str) -> None:
    """
    What:     Assert the loaded model's layer count/hidden size match EXPECTED_ARCH and that
              `model.model.layers` exists with that many blocks.
    Why:      Hooks and cached activations index `model.model.layers[L]`; a silent mismatch
              would put steering in the wrong place.
    Args:
        model: loaded HF model.  name: its HF id.
    Returns:  None.
    Raises / side effects: AssertionError on mismatch.
    """
    exp = EXPECTED_ARCH.get(name)
    cfg = model.config
    n = len(model.model.layers)
    assert n == cfg.num_hidden_layers, (n, cfg.num_hidden_layers)
    if exp:
        assert cfg.num_hidden_layers == exp["num_hidden_layers"], cfg.num_hidden_layers
        assert cfg.hidden_size == exp["hidden_size"], cfg.hidden_size


def chat_string(tok, messages: list, add_generation_prompt: bool = True) -> str:
    """
    What:     Render a list of {"role","content"} messages with the model's chat template.
    Why:      All prompts (A/B and multi-turn eval) must use the model's own template.
    Args:
        tok:      tokenizer.
        messages: [{"role": "system"|"user"|"assistant", "content": str}, ...].
        add_generation_prompt: append the "<|im_start|>assistant\n" header.
    Returns:  the prompt string (not tokenised).
    Raises / side effects: none.
    Example:  [{"role":"user","content":"hi"}] -> "<|im_start|>system\n...<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    """
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def stop_token_ids(tok, model) -> list:
    """
    What:     Collect the token ids that end an assistant turn.
    Why:      Without the right stop ids, generation runs to max_new_tokens (slow, and the model
              may hallucinate a further user turn).
    Args:
        tok: tokenizer.  model: loaded model.
    Returns:  sorted list of int token ids (for Qwen: <|im_end|> and <|endoftext|>).
    Raises / side effects: none.
    """
    ids = set()
    gen_eos = model.generation_config.eos_token_id
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif gen_eos:
        ids.update(gen_eos)
    for t in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(t)
        if tid is not None and tid != tok.unk_token_id:
            ids.add(tid)
    return sorted(ids)


def generate_batch(model, tok, prompts: list, max_new_tokens: int = 768) -> list:
    """
    What:     Greedy-decode a batch of prompt strings; return decoded continuations + token counts.
    Why:      Batched generation is the main throughput lever (brief Section 8).
    Args:
        model, tok: from load_model.
        prompts: list of chat-template strings (already containing the assistant header).
        max_new_tokens: generation cap.
    Returns:  list of (text: str, n_generated_tokens: int), in input order.
    Raises / side effects: GPU compute.
    """
    import torch
    # The chat template already contains special tokens, so don't add BOS/others again.
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    stops = stop_token_ids(tok, model)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             eos_token_id=stops, pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    results = []
    for row in new:
        # Count tokens up to and including the first stop token (rest is padding).
        n = len(row)
        for i, t in enumerate(row.tolist()):
            if t in stops:
                n = i + 1
                break
        results.append((tok.decode(row[:n], skip_special_tokens=True), n))
    return results
