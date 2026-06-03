# Architecture

This document describes the inference pipeline end to end: the design
principle that organises it, the model inventory, the two task-specific paths,
and the key algorithmic components. For *why* the design is shaped this way and
what we learned, see [FINDINGS.md](FINDINGS.md); for an honest accounting of
what is novel versus composed-from-published-work, see
[PROVENANCE.md](PROVENANCE.md).

## The task

Food image-to-text retrieval over two splits, scored by their harmonic mean.

- **T1 — multi-label ingredient retrieval.** 6,756 images × 399 captions of the
  form `"A plate of food containing {ingredient}"`. Metric: F1 with adaptive
  top-k, k ∈ [1, 6].
- **T2 — single-label dense-caption retrieval.** 2,892 images × 4,650
  compositional captions of the form `"A {cuisine} dish of {method} {protein}
  with {starch} and {sauce}, served on a {plating}"`. Metric: argmax accuracy.

The two splits look like the same problem ("image → text") but reward different
architectures — see [FINDINGS.md](FINDINGS.md), Finding 2.

## The organising principle: a cache-as-API boundary

Every neural component — 14+ models — terminates at a single artefact type: a
`(N_images, N_captions)` float32 `.npy` similarity matrix written to
`submissions/`. T1 matrices are `(6756, 399)`; T2 matrices are `(2892, 4650)`.

```
   GPU side (slow, hours)                CPU side (fast, seconds)
   ──────────────────────                ────────────────────────
   encoders / rerankers / VLMs    ──▶    build_ensemble.py  (z-row average)
   write .npy similarity matrices  .npy  phase2_full_variant.py (NNN→DSL→
                                          adaptive-k→Borda) → predictions.csv
```

- The **encoder scripts** own everything model-specific: weight loading, prompt
  templating, mixed precision, batching, and the separate venvs for
  incompatible `transformers` pins. They emit `.npy`. They never emit a CSV.
- The **fusion code never imports torch.** `scripts/build_ensemble.py` is ~50
  lines of NumPy (per-row z-score, then average a list of `.npy` files).
  `scripts/phase2_full_variant.py` is ~250 lines containing the entire fusion
  recipe as pure array operations.

The payoff is a 3–4 order-of-magnitude cost asymmetry: a VLM forward pass over
the test set takes minutes to hours, but recomputing a full fusion variant from
cached `.npy` takes **seconds**. The two design axes move independently —
*what to fuse* (a list of `.npy` inputs to `build_ensemble.py`) and *how to
fuse* (the fixed post-processing recipe in `phase2_full_variant.py`). Adding an
encoder is one new `--sim-paths` argument; trying a new fusion recipe is one
edit to one file. This is what made the pipeline tractable to iterate on. It
also has a real cost — encoder-level bugs (a sign error, an axis swap) hide
behind the cache because neither layer alone can detect them; see
[FINDINGS.md](FINDINGS.md), "What this design cost".

## Model inventory

### Dense image–text encoders (both splits)

| Encoder | Role |
|---|---|
| SigLIP2-SO400M-384 | strongest single zero-shot CLIP for food |
| OpenCLIP ViT-bigG-14 (LAION-2B) | scale + pretraining-distribution diversity |
| DFN5B-CLIP-H/14-378 | data-filtered CLIP; also the F4-ITS image tower |
| LLM2CLIP (Llama-grounded text tower) | LLM-grounded text encoder; F4-ITS variant |
| Stage1-LoRA (SigLIP2 fine-tune) | food-domain LoRA, r=16 α=32, sigmoid loss |
| Jina-Embeddings-v4 (single-vector) | additional dense encoder (T1 + T2) |

All produce L2-normalised embeddings; cosine similarity gives one
`(N_img, N_cap)` matrix per encoder. Bases are combined by **per-row z-score
then average** (`zrow`) — soft-additive fusion, which is the only integration
pattern that was stable for us (Finding 3).

### T1-only signals

| Signal | Role |
|---|---|
| BGE-large (text–text) | ingredient-match retrieval lane against the 399 vocab |
| Qwen3.5-4B ingredient list | VLM enumerates ingredients → boolean prior (w=0.20) |
| Multi-template prompt ensembling | 5 templates/ingredient, averaged in text space |
| TTA (3 scales × flip + 5-crop) | image embedding = mean over 10 views |

### T2-only signals

| Signal | Role |
|---|---|
| Slot-parse | regex over the 6 caption slots → weighted Jaccard prior (w=0.20) |
| Qwen3-VL-Reranker-8B | top-K rerank probs, scattered onto BLIP-ITM columns (w=20.0) |
| BLIP-ITM-Large | cross-encoder; supplies the candidate columns for the scatter |
| F4-ITS bidirectional (DFN5B, LLM2CLIP) | image + VLM-caption query fusion (w=0.50 each) |
| Jina-v4 multi-vector MaxSim | ColPali-style late interaction, image as query (w=0.50) |
| Q3VL-Embedding-8B | dense MLLM embedder (w=0.50) |
| Qwen3.5-4B / InternVL2.5-8B-AWQ captions | feed F4-ITS and slot-parse |

## T1 path (multi-label)

Four diverse base ensembles are built, then decision-level fused:

1. `ens6way_dfn5b` — 6-way DFN5B-anchored
2. `ens7way_jv4` — 6-way + Jina-v4 single-vector
3. `ens6way_multicap` — 6-way with multi-template prompt-ensembled text
4. `ens6way_tta` — 6-way with TTA-augmented image embeddings

For each base: `NNN(zrow(base), K=20, λ=0.3)` → add Qwen ingredient prior at
w=0.20 → `adaptive_k_gap(k_min=1, k_max=6)`. The four prediction sets are
**Borda-fused** (keep an ingredient if ≥ 3 of 4 sets include it; fall back to
the anchor set if none qualifies).

## T2 path (single-label)

```
pre = zrow(6-way base)
    + 0.20 · zrow(slot_parse)
    + 20.0 · qwen_rerank_scatter   (Qwen3-VL-Reranker top-K probs scattered
                                     onto BLIP-ITM candidate columns, min-max)
    + 0.50 · zrow(f4its_dfn5b)
    + 0.50 · zrow(jv4_multivector)
    + 0.50 · zrow(f4its_llm2clip)
    + 0.50 · zrow(q3vl_embedding)
```

Three NNN variants are applied to `pre`, each followed by asymmetric DSL
(T=3.0) and argmax:

- count-based, K=20, λ=3.0
- count-based, K=20, λ=2.0
- paper-proper, K=20, λ=0.5

The three argmax arrays are **Borda-fused** (plurality, threshold=2,
anchor = first variant) for the final T2 prediction.

## Key algorithmic components

All implemented in `scripts/phase2_full_variant.py`.

### NNN hubness correction — arXiv 2410.24114 (EMNLP 2024)

```python
def nnn_count_based(sim, K, lam):       # log-frequency hub penalty (our variant)
    topk = argpartition(-sim, K, axis=1)[:, :K]
    kappa = bincount(topk.ravel(), minlength=sim.shape[1]).astype(float)
    kappa = maximum(kappa, 1.0)
    beta = log(kappa / kappa.mean())
    return sim - lam * beta[None, :]

def nnn_paper_proper(sim, K, lam):      # mean of top-K column similarities
    topk_q = argpartition(-sim, K, axis=0)[:K, :]
    beta = take_along_axis(sim, topk_q, axis=0).mean(axis=0)
    return sim - lam * beta[None, :]
```

The `count_based` form is a variant of the published method (see
[PROVENANCE.md](PROVENANCE.md) for its honest origin story).

### Asymmetric DSL (CAMoE)

```python
def dsl_asym(A, T):
    Ap = softmax(A.T, T=T).T   # column softmax with temperature T
    return softmax(A * Ap, T=1.0)
```

### Adaptive-k gap decode (T1)

```python
def adaptive_k_gap(sim_row, k_min, k_max):
    order = argsort(-sim_row)
    top   = sim_row[order[:k_max]]
    cut   = clip(argmax(top[:-1] - top[1:]) + 1, k_min, k_max)
    return sorted(order[:cut].tolist())
```

### Borda decision-level fusion

- **T1 (multi-label):** keep an ingredient if ≥ threshold input sets contain it.
- **T2 (single-label):** plurality vote; override the anchor only if ≥ threshold
  voters agree on a non-anchor candidate.

## Provenance of the methods

| Component | Source |
|---|---|
| NNN hubness correction | arXiv 2410.24114 (EMNLP 2024) |
| Asymmetric DSL / CAMoE | CAMoE / DSL line of work |
| F4-ITS bidirectional fusion | arXiv 2508.17037 |
| ColPali multi-vector MaxSim | arXiv 2407.01449 (ColBERT lineage) |
| CLIP prompt ensembling | Radford et al. 2021 (arXiv 2103.00020) |
| Borda count fusion | Ho, Hull & Srihari, IEEE TPAMI 1994 |

Nothing here is claimed as a novel method. See [PROVENANCE.md](PROVENANCE.md).
