# MOPD Two-4090 Remote Teacher Runbook

This runbook is for a two-machine smoke test:

- Teacher machine: one RTX 4090, runs hidden-state teacher servers.
- Training machine: one RTX 4090, runs ms-swift MOPD training.

The smoke uses `Qwen/Qwen3.5-0.8B` for all three teacher roles first. After the path is verified, replace only the `codegen` teacher with a larger code teacher if the hardware can load it.

## Requirements

Both machines need the same modified ms-swift tree:

```bash
/matt/MOPD/ms-swift
```

Use the local source tree, not the system `swift` command:

```bash
PYTHONPATH=/workspace/ms-swift python swift/cli/rlhf.py ...
```

Model path used below:

```bash
/models/Qwen3.5-0.8B
```

If the model is already in Hugging Face cache, either symlink it to `/models/Qwen3.5-0.8B` or replace the path in all commands.

Required network:

- Training machine must reach teacher machine on ports `8001`, `8002`, `8003`.
- Prefer Docker `--network host`.

## Teacher Machine

Start the container:

```bash
docker run --gpus all --network host \
  -v /matt/MOPD/ms-swift:/workspace/ms-swift \
  -v /models:/models \
  -it your_image bash
```

Inside the container:

```bash
cd /workspace/ms-swift
export PYTHONPATH=/workspace/ms-swift
```

Start three hidden-state teacher servers on the same 4090:

```bash
CUDA_VISIBLE_DEVICES=0 python examples/train/rlhf/gkd/mopd_hidden_server.py \
  --model /models/Qwen3.5-0.8B \
  --host 0.0.0.0 \
  --port 8001 \
  --torch_dtype bf16
```

Open two more shells in the same container, or run them in background:

```bash
CUDA_VISIBLE_DEVICES=0 python examples/train/rlhf/gkd/mopd_hidden_server.py \
  --model /models/Qwen3.5-0.8B \
  --host 0.0.0.0 \
  --port 8002 \
  --torch_dtype bf16
```

```bash
CUDA_VISIBLE_DEVICES=0 python examples/train/rlhf/gkd/mopd_hidden_server.py \
  --model /models/Qwen3.5-0.8B \
  --host 0.0.0.0 \
  --port 8003 \
  --torch_dtype bf16
```

Expected output includes:

```text
Uvicorn running on http://0.0.0.0:8001
Uvicorn running on http://0.0.0.0:8002
Uvicorn running on http://0.0.0.0:8003
```

Check GPU memory:

```bash
nvidia-smi
```

For 0.8B smoke, three servers should fit on one 4090.

## Training Machine

Start the container:

```bash
docker run --gpus all --network host \
  -v /matt/MOPD/ms-swift:/workspace/ms-swift \
  -v /models:/models \
  -v /data:/data \
  -it your_image bash
```

Inside the container:

```bash
cd /workspace/ms-swift
export PYTHONPATH=/workspace/ms-swift
export TEACHER_IP=<teacher_machine_ip>
```

Replace `<teacher_machine_ip>` with the teacher machine intranet IP.

Verify the teacher API:

```bash
python - <<'PY'
import io
import os
import requests
import torch

teacher_ip = os.environ["TEACHER_IP"]
payload = {
    "input_ids": [[1, 2, 3, 4]],
    "attention_mask": [[1, 1, 1, 1]],
    "dtype": "bf16",
}

for port in [8001, 8002, 8003]:
    url = f"http://{teacher_ip}:{port}/v1/mopd/hidden_states"
    r = requests.post(url, json=payload, timeout=60)
    r.raise_for_status()
    obj = torch.load(io.BytesIO(r.content), map_location="cpu")
    print(port, tuple(obj["hidden_states"].shape), obj["hidden_states"].dtype, obj["seq_lens"].tolist())
PY
```

Expected:

```text
8001 (1, 4, 1024) torch.bfloat16 [4]
8002 (1, 4, 1024) torch.bfloat16 [4]
8003 (1, 4, 1024) torch.bfloat16 [4]
```

Create smoke dataset:

```bash
cat > /data/mopd_smoke.jsonl <<'EOF'
{"messages":[{"role":"user","content":"Solve 1+1."},{"role":"assistant","content":"2"}],"task":"reasoning"}
{"messages":[{"role":"user","content":"Write a Python add function."},{"role":"assistant","content":"def add(a, b):\n    return a + b"}],"task":"codegen"}
{"messages":[{"role":"user","content":"Plan how to inspect files and edit main.py."},{"role":"assistant","content":"Inspect the files, identify the target change, edit main.py, then run a focused check."}],"task":"agent"}
EOF
```

Run the 2-step MOPD smoke:

```bash
CUDA_VISIBLE_DEVICES=0 \
TRL_EXPERIMENTAL_SILENCE=1 \
PYTHONPATH=/workspace/ms-swift \
python swift/cli/rlhf.py \
  --rlhf_type gkd \
  --model /models/Qwen3.5-0.8B \
  --dataset /data/mopd_smoke.jsonl \
  --split_dataset_ratio 0 \
  --dataset_num_proc 1 \
  --dataloader_num_workers 0 \
  --dataset_shuffle false \
  --tuner_type lora \
  --mopd_enable true \
  --mopd_teacher_servers reasoning=http://${TEACHER_IP}:8001,codegen=http://${TEACHER_IP}:8002,agent=http://${TEACHER_IP}:8003 \
  --mopd_teacher_heads reasoning=/models/Qwen3.5-0.8B,codegen=/models/Qwen3.5-0.8B,agent=/models/Qwen3.5-0.8B \
  --mopd_teacher_weights 'reasoning=reasoning:0.75,codegen:0.05,agent:0.20;codegen=codegen:0.75,reasoning:0.05,agent:0.20;agent=agent:0.75,reasoning:0.05,codegen:0.20' \
  --mopd_task_column task \
  --mopd_default_task codegen \
  --mopd_hidden_dtype bf16 \
  --mopd_loss_chunk_size 8 \
  --beta 1.0 \
  --sft_alpha 0.0 \
  --lmbda 0.0 \
  --max_length 128 \
  --max_completion_length 16 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --max_steps 2 \
  --logging_steps 1 \
  --save_strategy no \
  --report_to none \
  --output_dir /data/output/mopd_2gpu_smoke
```

Expected training-side log signals:

```text
Using MOPD hidden-state teachers: ['agent', 'codegen', 'reasoning']
Loaded MOPD lm head `reasoning`
Loaded MOPD lm head `codegen`
Loaded MOPD lm head `agent`
global_step/max_steps: 2/2
```

Expected teacher-side log signals:

```text
POST /v1/mopd/hidden_states HTTP/1.1 200 OK
```

## Negative Connectivity Check

This optional check proves the training path is really calling remote teachers. Change the ports to unused ports and run `max_steps=1`; it should fail with connection refused:

```bash
--mopd_teacher_servers reasoning=http://${TEACHER_IP}:65501,codegen=http://${TEACHER_IP}:65502,agent=http://${TEACHER_IP}:65503
```

If the run succeeds with invalid ports, the wrong code path is being used. Check:

```bash
echo $PYTHONPATH
python - <<'PY'
import swift
print(swift.__file__)
PY
```

It must point to `/workspace/ms-swift/swift/__init__.py`.

## Larger Code Teacher

After the 0.8B smoke passes, replace only codegen:

Teacher machine:

```bash
CUDA_VISIBLE_DEVICES=0 python examples/train/rlhf/gkd/mopd_hidden_server.py \
  --model /models/Qwen3.6-27B \
  --host 0.0.0.0 \
  --port 8002 \
  --torch_dtype bf16
```

Training command:

```bash
--mopd_teacher_heads reasoning=/models/Qwen3.5-0.8B,codegen=/models/Qwen3.6-27B,agent=/models/Qwen3.5-0.8B
```

Important constraints:

- Teacher and student vocabularies must match.
- The teacher hidden size must match that teacher's LM head input dimension.
- The teacher LM head vocab size must match student vocab size.
- A 27B bf16 model usually does not fit on a single 4090. Use a smaller code teacher, quantized/offloaded serving, or more GPUs.

## Troubleshooting

Connection refused:

```bash
ss -ltnp | grep 800
curl http://${TEACHER_IP}:8001/docs
```

Wrong ms-swift code:

```bash
python - <<'PY'
import swift
print(swift.__file__)
PY
```

No `task` column in train dataset:

- Confirm the modified `swift/dataset/preprocessor/core.py` is present.
- Confirm logs show `features: ['messages', 'task']`.

Out of memory during full-vocab KL:

- Lower `--mopd_loss_chunk_size`, e.g. `4` or `2`.
- Lower `--max_length`.
- Keep `per_device_train_batch_size=1`.

Stop teacher servers:

```bash
pkill -f mopd_hidden_server.py
```
