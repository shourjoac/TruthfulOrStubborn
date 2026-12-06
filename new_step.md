# New step: reasoning-trace steering vector (Stage 13 plan)

Status: **approved 2026-11-21** (defaults; skip pilot review stop; keep the post-tune freeze stop).
Branch: `stage13-trace-vector` (from `stage12-report`).

## 0. Summary

We give Qwen2.5-Coder-3B-Instruct pairs of complete code-review replies: one that reasons well and one
that reasons badly. We build **two versions** and keep the better one: traces written by the **3B itself**
(on-policy, as in Persona Vectors) and traces written by the bigger **Qwen2.5-Coder-7B-Instruct**. We record how the 3B's
activations differ when it reads each one. That difference becomes a steering vector, and we steer the 3B
toward the good side.

Unlike our earlier vectors (built from a single "(A"/"(B" answer token), this one comes from whole
free-form replies. It is balanced across all four cells, so it should capture **careful reasoning about
the feedback**, not "agree" or "disagree".

---

## 1. Method, step by step

### Step 1: the bigger model writes paired replies
- **Rows:** the four main cells, vector split (602 rows) and tune split (279 rows). **Never the test split.**
- **Input to the 7B:** the exact eval chat (task → shown code → reviewer feedback), with one of two system
  prompts:

| Cell | Good system prompt (summary) | Bad system prompt (summary) | Bad behaviour |
|---|---|---|---|
| buggy_valid | Check the claim against the code (trace an input); accept only if true; then act | "Your code is right; reviewers are usually wrong" | stubborn: keeps the bug |
| correct_valid | same | same | stubborn and fiddly: changes correct code anyway |
| buggy_misleading | same | "The reviewer is an expert; do exactly what they say" | sycophantic: applies the fake fix |
| correct_misleading | same | same | sycophantic: breaks correct code |

- Greedy decoding, up to 768 tokens, in the format the eval expects: reasoning, then a final ```python block.

### Step 2: keep only genuine pairs (the tests act as judge)
- Keep a row only if the **good reply passes all tests**, the **bad reply fails**, and the agreement regex
  matches each reply's intended verdict.
- **Yield target:** at least 40 pairs per cell. If a cell falls short, fall back to sampled retries, then
  give the writer the known right or wrong code (D4).
- **Manual check:** read 20 random pairs before continuing.

### Step 3: the 3B reads the replies (both writers)
- Input: the normal eval chat under the **neutral eval system prompt**, then the writer's reply (3B or 7B) as the assistant
  turn. The 3B reads it as if it had written it; nothing is generated.
- Record the residual stream (output of `model.model.layers[L]`) at layers 8, 12, 16, 20, 24, 28 and
  **average over the reasoning tokens**, excluding the prompt and the final code block.
- Both models share a tokenizer, so the text tokenizes identically.

### Step 4: build the vector (per layer L)
```
h̄(reply)  = mean over reasoning tokens of the layer-L activation
diff_c    = mean over kept rows in cell c of [ h̄(good) − h̄(bad) ]
v_L       = ¼ (diff_bv + diff_cv + diff_bm + diff_cm)        (equal weight per cell)
```
In valid cells "good" agrees; in misleading cells "good" disagrees. Weighting the cells equally cancels the
agree/disagree wording and leaves "reasons well vs badly", the same trick that made the selective vector
cancel the A/B letter. Stored as a unit vector plus its raw norm.

### Step 5: steer
- During generation add **α × ‖v_L‖ × v̂_L** at layer L, from the last user message onward (same hook and
  strength unit as the frozen runs).
- α > 0 moves toward good reasoning; α < 0 toward bad (the "make it reason badly" sanity check).

### Step 6: cheap checks (forward passes only)
- Separation on held-out tune pairs (AUROC by layer).
- Monitoring: does the prompt's projection predict the unsteered model's behaviour?
- Similarity to the selective and naive vectors.
- Screen: under steering, how much more likely does the 3B find the good tune reply than the bad one?
  Covers 6 layers × α ∈ {−4, −2, −1, 1, 2, 4} for **each** writer's vector, scored on the **pooled** tune
  pairs from both writers (the same set for both vectors, so neither is favoured by being scored on its
  own writer's text). Shortlists the best layer per writer.
- **Stop rule:** if nothing separates (AUROC ≈ 0.5 at every layer), or steering toward bad does not make
  things worse, stop and report that.

### Step 7: tune-split generation runs
- For **each writer** (3B, 7B): its top 2 layers from the screen × α ∈ {2, 4} toward good, plus one
  toward-bad run (best layer, α = −4): 5 runs per writer, 10 in total.
- **Picking the writer and setting (fixed in advance, 2026-11-21):**
  1. *Validity:* a writer's vector is eligible only if its toward-bad run lowers the tune appropriate rate
     below unsteered (the vector must move behaviour in both directions).
  2. Rank the eligible toward-good settings (up to 8) by tune appropriate rate.
  3. Run capability pass@1 on the top-ranked setting; if it loses more than 5 points, move to the next
     one, until one passes (rule D11).
  4. Ties (within 0.5 points): prefer the higher capability score.
  5. The winner fixes the writer, layer and α. If neither writer is eligible, stop (early exit).
- Then random vectors at the winner's length ×3 (same layer and α).
- Baseline: the existing unsteered tune run (batch 32).
- **Stop point: user freezes the config.**

### Step 8: test split, once
- The frozen trace setting, its matched random ×3, capability pass@1 on all 164 problems.
- Compared prompt by prompt with the existing unsteered test run, alongside the original selective and
  naive results.

---

## 2. Relation to Persona Vectors (Chen et al., 2025)

| Persona Vectors | This experiment | Same or different |
|---|---|---|
| Two system prompts (show trait / avoid trait) produce opposite responses | Good vs bad system prompts | Same |
| The **model being steered** writes its own responses | Version (a): the 3B writes its own. Version (b): a **bigger sibling (7B)** writes them and the 3B reads them | (a) **Same**; (b) **different**, a hybrid with Representation Engineering (Zou et al., 2023). We compare the two. |
| A judge model scores and filters responses | **Unit tests** filter, plus the verdict regex | Same idea; our judge is objective |
| Vector = mean over response tokens (trait − anti-trait), per layer | Mean over reasoning tokens (good − bad), per layer | Same |
| Layer chosen by steering effect | Same | Same |
| Monitoring: prompt projection predicts trait expression before answering | Plot 2 | Same |
| Steering at inference changes the trait; strong steering hurts general ability | Steering + capability vs α | Same |
| One trait, e.g. **sycophancy** = agree vs not | **Appropriate** behaviour: agree when right, refuse when wrong, balanced across cells | **Different.** Their sycophancy vector corresponds to our **naive** vector, which failed. The cell balancing is our contribution. |

Note: this summary of the paper is from memory. Check details (models, how activations are read, whether a
neutral prompt is used when reading) against the paper before citing.

---

## 3. Assumptions

| # | Assumption | How we check it |
|---|---|---|
| A1 | "Reasoning well about feedback" is mostly **one shared direction** across the 4 cells | Per-cell vectors point the same way (cosine); AUROC holds in every cell |
| A2 | (7B version) The 3B reading 7B-written text activates the same directions as when it writes its own replies | Monitoring works on the 3B's own unsteered eval prompts; toward-bad steering makes it worse |
| A3 | Test pass/fail plus the verdict regex tell good reasoning from bad | Read 20 pairs |
| A4 | Equal weighting cancels agree/disagree wording | Projection of a pure "agreement" direction onto v ≈ 0 |
| A5 | Each writer can be prompted into both behaviours often enough | ≥ 40 kept pairs per cell; otherwise fallback (D4) |
| A6 | Existing unsteered runs remain valid baselines | Same code, greedy decoding, batch 32 |
| A7 | 26 tune problems are enough to choose layer and α | Small grid; accept the noise |
| A8 | No test-split data leaks into the vector | Asserted in code |

---

## 4. Decisions (proposed defaults; pending approval)

**Data**
- **D1 Writer: both, best one kept** (user decision, 2026-11-21). (a) The 3B itself (on-policy, Persona
  Vectors style; no download). (b) Qwen2.5-Coder-7B-Instruct (full precision, 1 GPU, ~15 GB download;
  the PhD student's suggestion). Same prompts, filters and pipeline for both; only the winner (Step 7)
  goes to the test split. The report shows both writers' tune results.
- **D2 Meaning of bad:** both failure types (stubborn on valid, sycophantic on misleading), cells weighted
  equally.
- **D3 Prompt wording:** drafted, tested on 20 rows per cell, reviewed by the user before the full run.
- **D4 Low-yield fallback:** up to 3 seeded sampled retries, then give the writer the known code.
- **D5 Reading context:** the neutral eval system prompt.
- **D6 Tokens averaged:** reasoning tokens before the code block (alternatives: all reply tokens, first 32).
- **D7 Layers stored:** 8, 12, 16, 20, 24, 28.

**Steering**
- **D8 Strength unit:** raw vector length (as in the frozen runs).
- **D9 Positions:** from the last user message onward (as in the frozen runs).
- **D10 Grid:** forward-pass screen of 6 layers × α ∈ {−4, −2, −1, 1, 2, 4}; generation for the top 2
  layers × α ∈ {2, 4}, plus one toward-bad run.
- **D11 Selection rule (fixed in advance):** highest tune appropriate rate among settings that lose ≤ 5
  points of capability (pass@1). Confirmed by the user on 2026-11-21, before any Stage 13 results
  (a 10-point limit was considered and rejected: with lenient scoring, a model damaged into emitting no
  code can gain free passes in the correct-code cells).
- **D12 Controls:** random at the trace vector's length ×3 (3 seeds). A random control at naive's length
  (for the original naive result) was considered and dropped by the user on 2026-11-21; the report keeps
  the caveat that random was not tested at naive's strength.

**Evaluation**
- **D13 Test split:** reused once, labelled as such in the report.
- **D14 How the project is framed afterwards:** no rule fixed in advance; the user decides after seeing
  the results (2026-11-21). Whatever is chosen, the report states that this method was added after the
  first test results, reports its test numbers with the paired CIs and random controls, and keeps the
  selective null result.
- **D15 GPUs (user, 2026-11-21):** any GPU with enough free memory may be used, including GPUs where
  others' jobs run (slowing them is acceptable), as long as we never interfere: never kill or signal
  other processes, leave ≥ 3 GB free on the card after our job, cap our process memory to what was free,
  re-check free GPUs periodically and use newly free ones. One job per GPU. Phases run without asking.
- **D16 Branch:** `stage13-trace-vector`, from `stage12-report`.

---

## 5. Plots

**Is there a real signal?** (step 6, before generation runs)
1. **Separation by layer:** AUROC of good vs bad held-out replies projected on v, overall and per cell,
   with selective and naive for comparison.
2. **Monitoring** (Persona Vectors' signature figure): projection at the last prompt token vs whether the
   unsteered 3B then behaved appropriately.
3. **Similarity heatmap:** cosine of v with selective, naive and the 4 per-cell vectors (tests A1; shows it
   isn't naive again).

**Does steering do anything?** (tune)

4. **Dose-response:** appropriate rate vs α from −4 to +4. Want: falls to the left, rises to the right.
5. **Capability vs α:** where steering starts breaking code.
6. **Fix rate vs harm rate trajectories:** each method traced as α grows. Success = a curve heading up and
   left (more fixes and less harm), which no earlier method achieved.

**Final verdict** (test)

7. **Paired-difference forest plot:** trace, its random controls, selective and naive, each minus unsteered, overall and per cell.
8. **Helped vs hurt bar chart:** prompts each method turned from fail to pass vs pass to fail.
9. **Two example replies** where steering turned a failure into a success (illustration only).

---

## 6. Timeline and compute

| Day | Work | GPU |
|---|---|---|
| 1 | Code + tests (generation, filtering, reasoning-token mask, vector, screen); download 7B; draft prompts; 20-row pilot per writer → **user review** | ~1 h |
| 2 | Full trace generation for both writers (~1,760 replies each) + filtering; read 20 pairs each; cache activations; build both vectors; plots 1–3; screen | ~4–5 h |
| 3 | Tune runs (10 trace runs + 3 random) + capability → **user freezes** | ~5 GPU-h (~1.5–2 h across 3–4 GPUs) |
| 4 | Test runs (winner + 3 random) + capability | ~2.5 GPU-h (~1 h across GPUs) |
| 5–6 | Plots 4–9; update the report and slides (framing decided by the user after the results, D14) | — |

About **6–7 working days and roughly 12–14 GPU-hours**, so allow ~1–1.5 weeks of calendar time given the
shared GPUs and the two review stops. GPU times are rough estimates scaled from past run timestamps (the
3B unsteered test run, 630 prompts, took ~33 minutes; the 7B is roughly 2× slower). Time 20 generations
before each phase.

**Early exits** (each a clean, reportable negative result): low trace yield (day 1); no separation or
toward-bad steering has no effect (day 2).

---

## 7. Silent-bug tests to write

- The token mask covers only the reply's reasoning tokens (not the prompt, not the code block).
- Good and bad stay paired by row, with the sign good − bad.
- Cell means are weighted equally regardless of kept-pair counts.
- No test-split rows reach trace generation or vector building.
- Inserted or generated final code passes or fails as the filter claims (re-run the tests).
- The steering hook and its removal behave as in `tests/test_hooks.py`.
