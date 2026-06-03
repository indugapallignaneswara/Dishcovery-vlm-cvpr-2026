# Findings

What we learned building a food image–text retrieval system on the Dishcovery
Mission II benchmark. The thesis in one line:

> Once your encoders are strong, the bottleneck is the score distribution, the
> task structure, and how you fuse — not model capacity.

The pipeline reaches a harmonic mean of ≈ **0.719** on the public benchmark,
starting from a SigLIP2 zero-shot baseline of ≈ 0.37. Almost none of that gain
came from a bigger or better-trained model. It came from the five findings
below — and from a roughly equal number of things that *didn't* work, which are
just as much a part of the result and are recorded honestly at the end.

A measurement caveat applies throughout: the per-change deltas below are
leaderboard deltas observed during development — *ablation observations*, not
isolated contributions of the shipped system, and in several cases local
validation pointed the opposite way (see Finding 4). Read them as directional
evidence for the finding, not as exact additive credit.

---

## Finding 1 — Hubness is the dominant failure mode

On a templated caption pool, a handful of generic captions absorb a
disproportionate share of images — a textbook hub-cluster pathology in
cross-modal retrieval. Single-encoder argmax collapses onto a few
high-frequency captions.

Correcting it was the single biggest lever in the whole project. A dual-softmax
/ NNN-style post-processing step — a few lines of NumPy, no training — recovered
**≈ +0.038** harmonic mean, more than any encoder we added. We ended up applying
three NNN variants at different λ and Borda-voting their argmaxes, for
robustness to the λ choice.

**Takeaway:** once encoders are strong, the score *distribution* is the
bottleneck, not capacity. Budget your effort accordingly.

## Finding 2 — Two subtasks, two different problems

T1 and T2 are both "image → text", but they reward different architectures.

- **T2 is slot-filling in disguise.** A compositional caption is really six
  attributes (cuisine / protein / starch / method / sauce / plating). Matching
  slot-by-slot — via regex slot-parse and a stronger MLLM embedder — gives
  consistent gains. A better embedder *helps here*.
- **T1 is attribute detection, not retrieval.** Short ingredient captions
  ("…containing almonds" vs "…containing walnuts") differ by one word and
  produce near-identical text vectors; CLIP's text tower saturates. The fix is
  to treat it as multi-label classification with priors (a VLM that *reads off*
  the ingredients), not to buy a bigger retriever. The same stronger embedder
  that helped T2 *did not help here*.

**Takeaway:** match the architecture to the structure of each task, not to the
surface fact that both are "image-to-text".

## Finding 3 — Integration discipline beats model count

Adding encoders helps only if you fuse them correctly. The empirical rule we
converged on: **soft additive fusion (per-row z-score, then average) is the only
stable integration pattern.** Each new encoder added this way contributed
≈ +0.002–0.010. Every alternative we tried was worse:

- **Hard replacement / gated signals: −0.035** (worst single failure). Letting
  a "confident" signal overwrite the base destroys good base predictions.
- **Reciprocal Rank Fusion: +0.029 local val → −0.019 leaderboard.** RRF throws
  away calibrated magnitudes and keeps only ranks; the calibration *was* the
  signal.

**Takeaway:** when downstream probabilities are uncalibrated, you cannot
threshold or replace — you can only soft-add and let agreement triangulate. This
is also why decision-level Borda fusion (over prediction sets, even over already
scored CSVs) is a useful iteration axis, not just score-level averaging.

## Finding 4 — Local validation anti-correlated with the benchmark

On the DSL temperature axis, our held-out validation split peaked at a
*different* temperature than the leaderboard did — the curves had opposite
optima. This was not a one-off:

- RRF: +0.029 val → −0.019 test
- dropping LLM2CLIP on a val ablation: val said drop → −0.004 test
- 7-view TTA: +0.010 val → −0.001 test

The val split (held out from train) and the benchmark images come from
different enough distributions that val *ranked changes wrongly*. We do not
report a correlation coefficient — the temperature sweep has too few points for
a valid rank correlation — but the opposite-peak shape is consistent and was
expensive to trust.

**Takeaway:** validate your validation set before you trust it to rank changes.
A held-out split is not automatically a faithful proxy.

## Finding 5 — A negative result: hubness ≠ optimal transport

A natural-looking idea is to replace the dual-softmax hubness fix with
Sinkhorn-Knopp (doubly-stochastic optimal transport), which sometimes edges DSL
on video-text retrieval. On this benchmark it **lost −0.033** (0.644 vs 0.677 on
a matched base).

The reason is structural. Sinkhorn enforces a near-bijective assignment between
images and captions. Video-text retrieval is usually bijective, so it fits
there. But the Dishcovery caption pools are templated and many images
*legitimately* share a caption — the ground-truth distribution *has* hubs.
Forcing doubly-stochastic transport fights the true structure. The right tool is
a soft hub-penalty (NNN/DSL), which discounts hubs without forbidding them.

**Takeaway:** match the correction to the structure of the ground truth. "It
worked on a different retrieval benchmark" is not transferable when the
assignment structure differs.

---

## What this design cost (honest accounting)

- **Encoder bugs hid behind the cache.** The encoder↔fusion contract is "write a
  sim matrix; we'll read it." Neither layer alone can catch a sign error or axis
  swap in that contract. Two such bugs (an NNN-formula axis error and a
  multi-vector MaxSim axis swap) produced plausible `.npy` and even improved the
  score *temporarily*; only ground-truth scoring caught them, slowly. The
  harness optimises fusion-variant throughput at the cost of
  encoder-correctness latency.
- **Fine-tuning was 0-for-4.** Every attempt to fine-tune an encoder on the
  templated caption distribution suffered mode collapse. The Stage1-LoRA that
  shipped works only with its learned projection *disabled* at inference. The
  gains came from composition, not training.
- **Signal double-counting is real.** Two signals that solve the same problem
  regress when both added: CSLS + DSL (both hubness) −0.002; an ingredient-bag
  signal + a symbolic matcher (both from the same Qwen ingredients) −0.001.
  Diversity has to be *independent* diversity.
- **The best run was not always reproducible from source.** The headline number
  was assembled interactively at the CSV-fusion layer in a session whose exact
  recipe was not serialised. The version that *is* fully reproducible from these
  scripts lands ≈ 0.0004 (about half a basis point) below it. We chose to ship
  the reproducible number rather than an unreproducible recipe.

## The one-paragraph summary

We did not invent new methods. We composed published techniques — NNN hubness
correction, asymmetric DSL/CAMoE, F4-ITS bidirectional fusion, ColPali
multi-vector MaxSim, CLIP prompt ensembling, TTA, Borda fusion — over six strong
pretrained encoders plus two generative-VLM priors, and built an iteration
harness that let us evaluate hundreds of compositions in days. The score climbed
because we treated the *score distribution*, the *task structure*, and the
*fusion discipline* as the real problem, not model capacity. See
[PROVENANCE.md](PROVENANCE.md) for a component-by-component novelty audit.
