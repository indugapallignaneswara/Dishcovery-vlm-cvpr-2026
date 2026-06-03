#!/bin/bash
# End-to-end inference pipeline: encoders -> base ensembles -> fusion -> CSV.
#
# Inputs expected at:
#   data/kaggle_test/dishcovery_26/Baseline/Test1/{images.txt,captions.txt,imgs/}
#   data/kaggle_test/dishcovery_26/Baseline/Test2/{images.txt,captions.json,imgs/}
#   data/models/<provider_modelname>/    (HuggingFace snapshots; see docs/SETUP.md)
#   checkpoints/stage1_best.pt           (custom Stage1-LoRA fine-tune)
#
# Output:
#   submissions/predictions.csv
#
# Stage A (encoders) is GPU-bound and dominated by the VLMs; it writes one
# (N_imgs, N_caps) .npy similarity matrix per encoder under submissions/.
# Stages B and C are pure NumPy on CPU and run in seconds from the cached .npy.
# See docs/ARCHITECTURE.md for the design rationale (the cache-as-API boundary).

set -euo pipefail

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false

T1_IMGS_TXT="data/kaggle_test/dishcovery_26/Baseline/Test1/images.txt"
T1_CAPS_TXT="data/kaggle_test/dishcovery_26/Baseline/Test1/captions.txt"
T2_IMGS_TXT="data/kaggle_test/dishcovery_26/Baseline/Test2/images.txt"

OUT_CSV="submissions/predictions.csv"

mkdir -p logs submissions
LOG="logs/run_$(date -u +%Y%m%dT%H%M%S).log"
T0=$(date +%s)

stage() {
  local NAME="$1"
  local TS=$(date -u +%H:%M:%S)
  local DT=$(( $(date +%s) - T0 ))
  echo "[$TS  +${DT}s]  $NAME" | tee -a "$LOG"
}

# === Stage A: encoder forward passes ========================================
# Each encoder writes its (N_imgs, N_caps) similarity matrix to submissions/.
# These are independent and may be parallelised across GPUs.

stage "A.1 - SigLIP2-SO400M-384"
python scripts/siglip2_encode.py        --split test1 2>&1 | tee -a "$LOG"
python scripts/siglip2_encode.py        --split test2 2>&1 | tee -a "$LOG"

stage "A.2 - OpenCLIP ViT-bigG-14"
python scripts/openclip_bigg_encode.py  --split test1 2>&1 | tee -a "$LOG"
python scripts/openclip_bigg_encode.py  --split test2 2>&1 | tee -a "$LOG"

stage "A.3 - LLM2CLIP (run under .venv_llm2clip; see docs/SETUP.md)"
.venv_llm2clip/bin/python scripts/llm2clip_encode.py --split test1 2>&1 | tee -a "$LOG"
.venv_llm2clip/bin/python scripts/llm2clip_encode.py --split test2 2>&1 | tee -a "$LOG"

stage "A.4 - Stage1-LoRA"
python scripts/stage1_lora_encode.py    --checkpoint checkpoints/stage1_best.pt --split test1 2>&1 | tee -a "$LOG"
python scripts/stage1_lora_encode.py    --checkpoint checkpoints/stage1_best.pt --split test2 2>&1 | tee -a "$LOG"

stage "A.5 - DFN5B-CLIP-H14-378"
python scripts/dfn5b_encode.py          --split test1 2>&1 | tee -a "$LOG"
python scripts/dfn5b_encode.py          --split test2 2>&1 | tee -a "$LOG"

stage "A.6 - BGE ingredient match (T1 only)"
python scripts/bge_ing_match_encode.py 2>&1 | tee -a "$LOG"

stage "A.7 - Q3VL-Embedding-8B (T2 dense)"
python scripts/q3vl_embed_encode.py     --split Test2 2>&1 | tee -a "$LOG"

stage "A.8 - Jina-v4 single-vector (T1 + T2; run under .venv_jv4)"
.venv_jv4/bin/python scripts/jina_v4_encode.py --split test1 2>&1 | tee -a "$LOG"
.venv_jv4/bin/python scripts/jina_v4_encode.py --split test2 2>&1 | tee -a "$LOG"

stage "A.9 - Jina-v4 multi-vector ColPali MaxSim (T2; run under .venv_jv4)"
.venv_jv4/bin/python scripts/jv4_multivector_encode.py 2>&1 | tee -a "$LOG"
.venv_jv4/bin/python scripts/jv4_maxsim_recompute.py --direction image_query 2>&1 | tee -a "$LOG"

stage "A.10 - BLIP-ITM cross-encoder rerank (T2 top-K)"
python scripts/blip_cross_encoder_rerank.py 2>&1 | tee -a "$LOG"

stage "A.11 - Qwen3-VL-Reranker-8B (T2)"
python scripts/qwen3_reranker_t2.py 2>&1 | tee -a "$LOG"

stage "A.12 - Qwen3.5-4B caption generation per T2 image"
# Required by f4its_bidirectional_t2, f4its_llm2clip and slot_parse_t2.
python scripts/qwen_t2_caption_gen.py 2>&1 | tee -a "$LOG"

stage "A.13 - InternVL2.5-8B-AWQ caption generation per T2 image"
# Used by slot_parse_t2 for richer slot extraction. A missing file is tolerated
# (slot_parse_t2 falls back to qwen + pool captions only) but it materially
# improves T2 accuracy.
python scripts/internvl_t2_caption.py 2>&1 | tee -a "$LOG"

stage "A.14 - F4-ITS bidirectional fusion (DFN5B + LLM2CLIP)"
python scripts/f4its_bidirectional_t2.py --encoder dfn5b 2>&1 | tee -a "$LOG"
python scripts/f4its_llm2clip.py 2>&1 | tee -a "$LOG"

stage "A.15 - Multi-template T1 prompt ensembling (per-encoder)"
# Run once per CLIP-family encoder. The LLM2CLIP variant must execute under
# .venv_llm2clip because LLM2Vec pins an older transformers (>=4.46,<4.52).
python scripts/multi_template_t1.py --encoder siglip2 \
    --img-emb        submissions/zero_shot_embeddings/test1_img.npy \
    --output-sim     submissions/zero_shot_embeddings_mt5/test1_sim.npy \
    --output-txt-emb submissions/zero_shot_embeddings_mt5/test1_txt_avg.npy 2>&1 | tee -a "$LOG"
python scripts/multi_template_t1.py --encoder openclip_bigg \
    --img-emb        submissions/openclip_bigG_embeddings/test1_img.npy \
    --output-sim     submissions/openclip_bigG_embeddings_mt5/test1_sim.npy \
    --output-txt-emb submissions/openclip_bigG_embeddings_mt5/test1_txt_avg.npy 2>&1 | tee -a "$LOG"
python scripts/multi_template_t1.py --encoder dfn5b \
    --img-emb        submissions/dfn5b_embeddings/test1_img.npy \
    --output-sim     submissions/dfn5b_t1_sim_mt5.npy \
    --output-txt-emb submissions/dfn5b_embeddings_mt5/test1_txt_avg.npy 2>&1 | tee -a "$LOG"
.venv_llm2clip/bin/python scripts/multi_template_t1.py --encoder llm2clip \
    --img-emb        submissions/llm2clip_embeddings/test1_img.npy \
    --output-sim     submissions/llm2clip_embeddings_mt5/test1_sim.npy \
    --output-txt-emb submissions/llm2clip_embeddings_mt5/test1_txt_avg.npy 2>&1 | tee -a "$LOG"

stage "A.16 - TTA augmented encoding (per-encoder)"
# tta_encode.py runs three encoders independently; invoke once per --encoder.
python scripts/tta_encode.py --encoder siglip2 2>&1 | tee -a "$LOG"
python scripts/tta_encode.py --encoder openclip_bigg 2>&1 | tee -a "$LOG"
python scripts/tta_encode.py --encoder dfn5b 2>&1 | tee -a "$LOG"

stage "A.17 - Qwen ingredient list per T1 image"
python scripts/qwen_ing_list_t1.py --stage all 2>&1 | tee -a "$LOG"

stage "A.18 - Slot-parse boolean (T2)"
python scripts/slot_parse_t2.py 2>&1 | tee -a "$LOG"

# === Stage B: build T1 base ensembles + T2 base + Qwen prior ================
# Each ensemble is a per-row z-scored average of its constituent sim matrices.

stage "B.1 - T1 base 1 of 4: 6-way DFN5B-anchored ensemble"
python scripts/build_ensemble.py --output submissions/ens6way_dfn5b_t1.npy --sim-paths \
    submissions/zero_shot_embeddings/test1_sim.npy \
    submissions/openclip_bigG_embeddings/test1_sim.npy \
    submissions/llm2clip_embeddings/test1_sim.npy \
    submissions/stage1_lora_embeddings/test1_sim.npy \
    submissions/vlm_ing_match_bge/test1_sim.npy \
    submissions/dfn5b_embeddings/test1_sim.npy 2>&1 | tee -a "$LOG"

stage "B.2 - T1 base 2 of 4: 7-way with jv4 single-vector"
python scripts/build_ensemble.py --output submissions/ens7way_jv4_t1.npy --sim-paths \
    submissions/zero_shot_embeddings/test1_sim.npy \
    submissions/openclip_bigG_embeddings/test1_sim.npy \
    submissions/llm2clip_embeddings/test1_sim.npy \
    submissions/stage1_lora_embeddings/test1_sim.npy \
    submissions/vlm_ing_match_bge/test1_sim.npy \
    submissions/dfn5b_embeddings/test1_sim.npy \
    submissions/jina_v4_t1_sim.npy 2>&1 | tee -a "$LOG"

stage "B.3 - T1 base 3 of 4: 6-way multi-template prompt ensemble"
python scripts/build_ensemble.py --output submissions/ens6way_multicap_t1.npy --sim-paths \
    submissions/zero_shot_embeddings_mt5/test1_sim.npy \
    submissions/openclip_bigG_embeddings_mt5/test1_sim.npy \
    submissions/llm2clip_embeddings_mt5/test1_sim.npy \
    submissions/stage1_lora_embeddings/test1_sim.npy \
    submissions/vlm_ing_match_bge/test1_sim.npy \
    submissions/dfn5b_t1_sim_mt5.npy 2>&1 | tee -a "$LOG"

stage "B.4 - T1 base 4 of 4: 6-way TTA-augmented"
python scripts/build_ensemble.py --output submissions/ens6way_tta_t1.npy --sim-paths \
    submissions/zero_shot_tta_embeddings/test1_sim.npy \
    submissions/openclip_bigG_tta_embeddings/test1_sim.npy \
    submissions/llm2clip_embeddings/test1_sim.npy \
    submissions/stage1_lora_embeddings/test1_sim.npy \
    submissions/vlm_ing_match_bge/test1_sim.npy \
    submissions/dfn5b_tta_embeddings/test1_sim.npy 2>&1 | tee -a "$LOG"

stage "B.5 - T2 6-way base ensemble"
python scripts/build_ensemble.py --output submissions/ens6way_base_t2.npy --sim-paths \
    submissions/zero_shot_embeddings/test2_sim.npy \
    submissions/openclip_bigG_embeddings/test2_sim.npy \
    submissions/llm2clip_embeddings/test2_sim.npy \
    submissions/stage1_lora_embeddings/test2_sim.npy \
    submissions/dfn5b_embeddings/test2_sim.npy \
    submissions/jina_v4_t2_sim.npy 2>&1 | tee -a "$LOG"

stage "B.6 - Qwen ingredient prior matrix (T1)"
python scripts/build_qwen_prior_t1.py \
    --qwen-list-json submissions/qwen_ing_list_t1.json \
    --t1-images-txt  "$T1_IMGS_TXT" \
    --t1-captions-txt "$T1_CAPS_TXT" \
    --output submissions/qwen_ing_prior_t1.npy 2>&1 | tee -a "$LOG"

# === Stage C: full fusion + final CSV =======================================
stage "C - Full fusion: T2 stack + 3 NNN + Borda T2; T1 4-way Borda; final CSV"
python scripts/phase2_full_variant.py \
    --t2-base            submissions/ens6way_base_t2.npy \
    --slot-sim           submissions/slot_parse_t2_sim.npy \
    --qwen-rerank-probs  submissions/qwen3_reranker_t2_probs.npy \
    --blip-topk-cand     submissions/blip_xenc_rerank_t2_topk_cand.npy \
    --f4its-dfn5b-sim    submissions/f4its_dfn5b_t2_sim.npy \
    --jv4mv-sim          submissions/jv4_mv_t2_sim.npy \
    --f4its-llm-sim      submissions/f4its_llm2clip_t2_sim.npy \
    --q3vle-sim          submissions/q3vl_emb_t2_sim.npy \
    --t1-bases           submissions/ens6way_dfn5b_t1.npy \
                         submissions/ens7way_jv4_t1.npy \
                         submissions/ens6way_multicap_t1.npy \
                         submissions/ens6way_tta_t1.npy \
    --qwen-prior-t1      submissions/qwen_ing_prior_t1.npy \
    --t1-images-txt      "$T1_IMGS_TXT" \
    --t2-images-txt      "$T2_IMGS_TXT" \
    --output             "$OUT_CSV" 2>&1 | tee -a "$LOG"

WALL=$(( $(date +%s) - T0 ))
SHA=$(sha256sum "$OUT_CSV" | cut -d' ' -f1)
ROWS=$(wc -l < "$OUT_CSV")

stage "DONE  wall=${WALL}s  rows=${ROWS}  sha256=${SHA}"

cat >> "$LOG" << INNER

Output:    $OUT_CSV
Wall time: ${WALL} s ($(( WALL / 60 )) min $(( WALL % 60 )) sec)
SHA-256:   $SHA
Rows:      $ROWS  (expected 9649: 1 header + 6756 T1 + 2892 T2)
INNER

tail -10 "$LOG"
