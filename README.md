# Dishcovery-VLM: food image–text retrieval

A research codebase for **food image-to-text retrieval**, built on the
Dishcovery Mission II (CVPR 2026) benchmark. It composes a fleet of pretrained
vision-language encoders with score-distribution correction and decision-level
fusion to retrieve ingredient sets and dense compositional captions from food
photographs.

> **Thesis.** Once your encoders are strong, the bottleneck is the score
> distribution, the task structure, and how you fuse — not model capacity.

Starting from a SigLIP2 zero-shot baseline of ≈ 0.37 harmonic mean, the
pipeline reaches ≈ **0.719** on the public benchmark. Almost all of that gain
came from how signals are *corrected and combined*, not from a bigger model.
The story of what worked — and the negative results that shaped it — is in
[docs/FINDINGS.md](docs/FINDINGS.md).

## The two tasks

| | T1 — ingredient retrieval | T2 — dense-caption retrieval |
|---|---|---|
| Scale | 6,756 images × 399 captions | 2,892 images × 4,650 captions |
| Caption form | `"A plate of food containing {ingredient}"` | `"A {cuisine} dish of {method} {protein} with {starch} and {sauce}, served on a {plating}"` |
| Output | multi-label, adaptive top-k (1–6) | single-label argmax |
| Metric | F1 | accuracy |

Final score is the harmonic mean of the two. They look like one problem but
reward different architectures — see [FINDINGS.md](docs/FINDINGS.md), Finding 2.

## How it works, in one diagram

```
   GPU side (slow, hours)                  CPU side (fast, seconds)
   ──────────────────────                  ────────────────────────
   6 dense encoders + rerankers + VLMs     build_ensemble.py   (z-row average)
   each write a (N_img, N_cap) .npy   ─▶    phase2_full_variant.py
   similarity matrix                  .npy    NNN → DSL → adaptive-k → Borda
                                              → predictions.csv
```

Every neural component terminates at one artefact type — a `.npy` similarity
matrix — so fusion never touches a GPU. Recomputing a full fusion variant from
cache takes seconds, which is what makes the method tractable to iterate on. The
design and its trade-offs are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

```bash
# 1. Environments (one main + two for version-pinned encoders)
python3.10 -m venv .venv && source .venv/bin/activate
pip install -U pip wheel && pip install -r requirements.txt

# 2. Models (~80 GB) and data — see docs/SETUP.md for the download snippets
#    weights → data/models/ ; benchmark → data/kaggle_test/...

# 3. Run the full pipeline
bash run_pipeline.sh
# → submissions/predictions.csv
```

Full instructions, including the two extra virtualenvs (LLM2CLIP and Jina-v4
pin incompatible `transformers` versions) and the model download script, are in
[docs/SETUP.md](docs/SETUP.md). To understand the method without running
anything, the docs below need no setup.

## Repository layout

```
.
├── README.md
├── LICENSE                       Apache-2.0
├── run_pipeline.sh               end-to-end driver (encoders → fusion → CSV)
├── requirements*.txt             main + two pinned-encoder environments
├── configs/
│   ├── stack.yaml                fusion weights and post-processing constants
│   └── model_revisions.yaml      pinned HuggingFace revision SHAs
├── scripts/                      pipeline stages (encoders, ensembles, fusion)
├── src/                          importable package (data, models, training,
│                                 inference, metrics, utils)
└── docs/
    ├── SETUP.md                  environment, weights, data, determinism
    ├── ARCHITECTURE.md           the pipeline end to end + design rationale
    ├── FINDINGS.md               what we learned, incl. negative results
    ├── PROVENANCE.md             honest method-by-method novelty audit
    └── DATA_SOURCES.md           models, datasets, licenses, generated data
```

## Reading order

1. **[FINDINGS.md](docs/FINDINGS.md)** — the research payoff: five findings and
   the things that didn't work.
2. **[ARCHITECTURE.md](docs/ARCHITECTURE.md)** — the full pipeline and the
   cache-as-API design.
3. **[PROVENANCE.md](docs/PROVENANCE.md)** — what is novel vs. composed from
   published work (spoiler: almost nothing is novel as a *method*; the value is
   in execution and integration).
4. **[SETUP.md](docs/SETUP.md)** — when you want to actually run it.

## A note on scope

This is a system-integration study, not a methods paper. It composes published
techniques — NNN hubness correction, asymmetric DSL/CAMoE, F4-ITS, ColPali
multi-vector MaxSim, CLIP prompt ensembling, TTA, Borda fusion — over strong
pretrained encoders. No component is claimed as a novel method; see
[PROVENANCE.md](docs/PROVENANCE.md) for the honest accounting.

## Reproducibility

With pinned model revisions ([`configs/model_revisions.yaml`](configs/model_revisions.yaml)),
fixed seeds, and the determinism flags in [docs/SETUP.md](docs/SETUP.md), the
NumPy fusion stages are bit-reproducible. The dominant cost is the VLM encoder
passes; once their `.npy` outputs are cached, the entire fusion is
deterministic and fast.

## License & citation

Released under the [Apache License 2.0](LICENSE).

```bibtex
@misc{indugapalli2026dishcoveryvlm,
  author = {Indugapalli, Gnaneswara},
  title  = {Dishcovery-VLM: food image--text retrieval by
            encoder-fleet fusion and score-distribution correction},
  year   = {2026},
  note   = {CVPR 2026 Dishcovery Mission II Workshop},
  url    = {https://github.com/<your-username>/Dishcovery-vlm-cvpr-2026}
}
```

**Author:** Gnaneswara Indugapalli. Questions and issues are welcome via the
GitHub issue tracker.
