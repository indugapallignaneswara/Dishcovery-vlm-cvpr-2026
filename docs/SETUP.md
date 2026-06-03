# Setup

This guide takes a fresh machine to a runnable pipeline. If you only want to
understand the method, read [ARCHITECTURE.md](ARCHITECTURE.md) and
[FINDINGS.md](FINDINGS.md) instead — no environment is needed for those.

## 1. Hardware

| | |
|---|---|
| Developed on | NVIDIA RTX 3090 (24 GB, Ampere, bf16) |
| Recommended | NVIDIA A100 / H100 (80 GB) for the full VLM stack |
| Disk | ~100 GB free: ~80 GB model weights + intermediate `.npy` + dataset |

The full pipeline runs every model sequentially, so 24 GB is enough; the larger
cards just let you batch more aggressively and finish faster.

## 2. Software

| | |
|---|---|
| OS | Linux (Ubuntu 22.04 tested) |
| Python | 3.10 |
| CUDA | 12.1+ |
| PyTorch | 2.4+ (bf16-capable build) |

## 3. Environments

Most of the code runs in one virtualenv. Two encoder families pin incompatible
`transformers` versions, so they get their own environments. This is the only
real friction in setup — everything else is one `pip install`.

```bash
# Main environment
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install -r requirements.txt
deactivate

# LLM2CLIP (needs transformers 4.46.x)
python3.10 -m venv .venv_llm2clip
.venv_llm2clip/bin/pip install -U pip wheel
.venv_llm2clip/bin/pip install -r requirements-llm2clip.txt

# Jina-Embeddings-v4 (needs transformers 4.55.0 exactly)
python3.10 -m venv .venv_jv4
.venv_jv4/bin/pip install -U pip wheel
.venv_jv4/bin/pip install -r requirements-jina-v4.txt
```

`run_pipeline.sh` calls `.venv_llm2clip/bin/python` and `.venv_jv4/bin/python`
explicitly for the stages that need them; everything else uses whatever
`python` is on `PATH` (activate `.venv` before running).

## 4. Model weights

All HuggingFace revisions are pinned in
[`configs/model_revisions.yaml`](../configs/model_revisions.yaml). Download
everything (~80 GB) into `data/models/`:

```bash
source .venv/bin/activate
python - <<'PY'
from huggingface_hub import snapshot_download
models = [
    "google/siglip2-so400m-patch14-384",
    "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k",
    "apple/DFN5B-CLIP-ViT-H-14-378",
    "microsoft/LLM2CLIP-Llama3.2-1B-CC-Finetuned",
    "BAAI/bge-large-en-v1.5",
    "Salesforce/blip-itm-large-coco",
    "jinaai/jina-embeddings-v4",
    "Qwen/Qwen3-VL-Embedding-8B",
    "Qwen/Qwen3-VL-Reranker-8B",
    "Qwen/Qwen3.5-4B",
    "OpenGVLab/InternVL2_5-8B-AWQ",
]
for repo in models:
    snapshot_download(repo_id=repo,
                      local_dir=f"data/models/{repo.replace('/', '_')}")
PY
```

The custom **Stage1-LoRA** checkpoint (a LoRA fine-tune of SigLIP2, see
[DATA_SOURCES.md](DATA_SOURCES.md)) is not in this repo because of its size
(~1.8 GB). Place it at `checkpoints/stage1_best.pt`, or skip the Stage1-LoRA
encoder — it is one of six dense encoders and the pipeline degrades gracefully
without it.

## 5. Dataset layout

The pipeline reads the Dishcovery Mission II benchmark from:

```
data/kaggle_test/dishcovery_26/Baseline/
  Test1/
    images.txt        # 6756 image filenames, one per line
    captions.txt      # 399 ingredient captions, one per line
    imgs/             # 6756 image files
  Test2/
    images.txt        # 2892 image filenames
    captions.json     # JSON list of 4650 dense captions
    imgs/             # 2892 image files
```

The benchmark is hosted on Kaggle
([Dishcovery Mission II — CVPR 2026](https://www.kaggle.com/competitions/dishcovery-mission-ii-cvpr-2026)):

```bash
kaggle competitions download -c dishcovery-mission-ii-cvpr-2026 -p data/kaggle_test/
unzip -q data/kaggle_test/*.zip -d data/kaggle_test/dishcovery_26/Baseline/
```

Every script accepts `--test-base` (or the individual `--images-txt` /
`--captions` flags) if your data lives elsewhere; the path above is just the
default.

## 6. Determinism

Set these before any run (the driver exports them for you):

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
```

Scripts also set `torch.manual_seed(0)`, `cudnn.deterministic=True`, and
`torch.use_deterministic_algorithms(True, warn_only=True)`. With pinned weights
and these flags the fusion stages are bit-reproducible; some FlashAttention
kernels are non-deterministic, so the SDPA fallback is used by default.

## 7. Run it

```bash
source .venv/bin/activate
bash run_pipeline.sh
```

Output: `submissions/predictions.csv` (9,649 rows: 1 header + 6,756 T1 +
2,892 T2), with per-stage timing in `logs/run_<timestamp>.log`.

To iterate on fusion without re-encoding, run only Stage C — see
[ARCHITECTURE.md](ARCHITECTURE.md) for why the encoder/fusion split makes that
the fast inner loop.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| OOM during Qwen / Qwen3-VL encoding | lower `--img-batch` to 1; set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| `ImportError: transformers<4.52 required` (LLM2CLIP) | run that stage under `.venv_llm2clip` |
| `ImportError: auto_docstring` (Jina-v4) | use `.venv_jv4` (transformers must be exactly 4.55.0) |
| `ImportError: flash_attn` | optional; the code falls back to SDPA automatically |
| CSV differs across two cold runs | force `cudnn.deterministic=True` and SDPA attention |
