# Method provenance / novelty audit

A reviewer's-eye classification of every meaningful component against the
published literature. The goal is that any claim made about this work is one a
reviewer would not push back on. This is an audit, not a marketing brief.

**Classification key**

- **(a)** clean reimplementation of a published method
- **(b)** adaptation of a published method to a new domain or data
- **(c)** plausibly novel — defensible as new
- **(d)** standard ML engineering — no novelty claimed

## Component classification

| Component | Class | Notes |
|---|---|---|
| SigLIP2 / OpenCLIP / DFN5B / LLM2CLIP / Jina-v4 / Q3VL encoders | (d) | off-the-shelf, forward passes only |
| Stage1-LoRA fine-tune of SigLIP2 | (b) | standard LoRA (r=16, α=32, sigmoid loss) on the food caption pool |
| BGE-large as a T1 text–text matcher | (b) | repurposed sentence encoder against the ingredient vocabulary |
| Z-row averaging of encoder sims | (d) | textbook score-level ensembling |
| Multi-template prompt averaging | (a) | the CLIP zero-shot recipe (Radford et al. 2021) |
| TTA (3 scales × flip + 5-crop) | (a) | classic CLIP/CNN test-time augmentation |
| NNN paper-proper (mean of top-K) | (a) | direct port of arXiv 2410.24114 |
| NNN count-based (log-frequency hub penalty) | (c-weak) | see below |
| Three-λ NNN + Borda over argmaxes | (c-weak) | a hyperparameter ensemble of one method |
| Asymmetric DSL / CAMoE | (a) | column-softmax-with-temperature trick; T=3 is tuned |
| F4-ITS bidirectional (DFN5B) | (a) | arXiv 2508.17037 with the paper's recommended weights |
| F4-ITS on LLM2CLIP | (b) | trivial swap of text encoder |
| Jina-v4 multi-vector MaxSim | (a) | ColPali-style late interaction (arXiv 2407.01449) |
| Qwen3-VL-Reranker scatter-and-add | (b) | two-stage retrieval + sparse-dense fusion (DPR/ColBERT lineage) |
| Slot-parse T2 | (d) | hand-crafted keyword dictionaries against a known template |
| Qwen ingredient list → boolean prior | (b) | generative-VLM-as-classifier with parse-back-to-vocab |
| Adaptive-k gap decode | (d) | knee/largest-gap thresholding, decades old in IR |
| Borda T1 / T2 fusion | (a) | majority/plurality multi-label fusion (Ho, Hull & Srihari 1994) |

## The two things closest to original

1. **The count-based NNN variant** (`β = log(κ / mean κ)`, a log-frequency hub
   penalty). This exact form is not in arXiv 2410.24114, which uses the mean of
   top-K similarities. It lives in the neighbourhood of the older hubness
   literature (Radovanović et al. 2010; Mutual Proximity; Local Scaling). A
   reviewer would call it a *defensible variant*, not a foundational method.
   Honest origin: it began as an axis error of the original NNN during
   development, and the "fixed" form happened to outperform the literal
   published formulation. We describe it that way — found empirically, not
   derived from principle.

2. **Borda over multiple NNN temperatures.** We could not find prior work that
   ensembles several hubness-correction strengths and plurality-votes their
   argmaxes. But conceptually this is "Borda over a hyperparameter sweep of one
   method" — an empirical robustness trick, not a new algorithm.

## The honest take

Essentially nothing in the pipeline is novel *as a method*. What it is, is a
careful system integration of seven published techniques over six strong
encoders plus generative-VLM priors. The result is best characterised as
execution quality:

- encoder-level ensemble diversity (text towers from CLIP / LLM-grounded /
  VLM-grounded families; ViTs from 224 to 384 resolution),
- careful per-row z-score normalisation before fusing encoders with very
  different similarity distributions,
- two correctness fixes found during development (NNN formula axis; multi-vector
  MaxSim direction),
- disciplined Borda fusion at both T1 and T2, including decision-level voting
  over already-scored prediction CSVs,
- the cache-as-API harness (see [ARCHITECTURE.md](ARCHITECTURE.md)) that made
  hundreds of fusion experiments cheap.

If written up, this is a **system description with ablations**, not a methods
paper — and the strongest defensible contributions are the count-based NNN
variant (described honestly), the iteration harness, and a reproducible bundle.
