#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/data/nvme1/matt/MOPD/ms-swift}"
DATASET="${DATASET:-/data/nvme1/matt/MOPD/gap_data_local_15k/mopd_gap_mixed_15k_len8k_with_lengths.jsonl}"
STUDENT="${STUDENT:-/data/nvme1/weights/Qwen3.5-2B-32L}"

REASONING_SERVER="${REASONING_SERVER:-http://10.31.6.7:38101}"
CODEGEN_SERVER="${CODEGEN_SERVER:-http://10.31.6.7:38102}"
AGENT_SERVER="${AGENT_SERVER:-http://10.31.6.7:38103}"

REASONING_HEAD="${REASONING_HEAD:-/data/nvme1/weights/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2}"
CODEGEN_HEAD="${CODEGEN_HEAD:-/data/nvme1/weights/Qwen3.6-27B}"
AGENT_HEAD="${AGENT_HEAD:-/data/nvme1/weights/Qwen3.5-27B-GLM5.1-Distill-v1}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
NPROC_PER_NODE="${NPROC_PER_NODE:-6}"
MASTER_PORT="${MASTER_PORT:-29665}"
TRAIN_ITERS="${TRAIN_ITERS:-20}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/matt/mopd_qwen35_2b32l_mixed_gap_smoke}"
TP="${TP:-2}"
PP="${PP:-1}"
CP="${CP:-1}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-3}"
GENERATION_BATCH_SIZE="${GENERATION_BATCH_SIZE:-6}"
GROUP_BY_LENGTH="${GROUP_BY_LENGTH:-true}"
MOPD_CACHE_TEACHER_HEADS="${MOPD_CACHE_TEACHER_HEADS:-true}"
MOPD_LOSS_CHUNK_SIZE="${MOPD_LOSS_CHUNK_SIZE:-64}"
USE_VLLM="${USE_VLLM:-false}"

python - <<PY
import urllib.request

servers = {
    "reasoning": "${REASONING_SERVER}",
    "codegen": "${CODEGEN_SERVER}",
    "agent": "${AGENT_SERVER}",
}
for name, url in servers.items():
    with urllib.request.urlopen(url.rstrip("/") + "/docs", timeout=5) as resp:
        print(f"{name}: {resp.status} {url}")
PY

cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}"
export TRL_EXPERIMENTAL_SILENCE=1
export CUDA_VISIBLE_DEVICES
export NPROC_PER_NODE
export MASTER_PORT

python -m swift.cli._megatron.main rlhf \
  --rlhf_type gkd \
  --model "${STUDENT}" \
  --model_type qwen3_5 \
  --dataset "${DATASET}" \
  --split_dataset_ratio 0 \
  --dataset_num_proc 1 \
  --dataloader_num_workers 0 \
  --dataset_shuffle true \
  --mopd_enable true \
  --mopd_teacher_servers "reasoning=${REASONING_SERVER},codegen=${CODEGEN_SERVER},agent=${AGENT_SERVER}" \
  --mopd_teacher_heads "reasoning=${REASONING_HEAD},codegen=${CODEGEN_HEAD},agent=${AGENT_HEAD}" \
  --mopd_teacher_weights "reasoning=reasoning:0.75,codegen:0.05,agent:0.20;codegen=codegen:0.75,reasoning:0.05,agent:0.20;agent=agent:0.75,reasoning:0.05,codegen:0.20" \
  --mopd_task_column task \
  --mopd_default_task reasoning \
  --mopd_hidden_dtype bf16 \
  --mopd_cache_teacher_heads "${MOPD_CACHE_TEACHER_HEADS}" \
  --beta 1.0 \
  --sft_alpha 0.0 \
  --lmbda 0.0 \
  --use_vllm "${USE_VLLM}" \
  --max_length "${MAX_LENGTH}" \
  --tensor_model_parallel_size "${TP}" \
  --pipeline_model_parallel_size "${PP}" \
  --context_parallel_size "${CP}" \
  --micro_batch_size "${MICRO_BATCH_SIZE}" \
  --global_batch_size "${GLOBAL_BATCH_SIZE}" \
  --generation_batch_size "${GENERATION_BATCH_SIZE}" \
  --group_by_length "${GROUP_BY_LENGTH}" \
  --train_iters "${TRAIN_ITERS}" \
  --eval_iters 0 \
  --save_steps 1000 \
  --no_save_optim true \
  --no_save_rng true \
  --finetune true \
  --attention_backend flash \
  --padding_free false \
  --mopd_loss_chunk_size "${MOPD_LOSS_CHUNK_SIZE}" \
  --logging_steps 1 \
  --output_dir "${OUTPUT_DIR}"
