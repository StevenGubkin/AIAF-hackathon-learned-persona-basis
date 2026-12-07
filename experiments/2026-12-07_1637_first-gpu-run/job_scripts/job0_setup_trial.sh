#!/usr/bin/env bash
# Stage 0: venv, upstream, smoke test, pool, memory trial with --bs fallback (16 -> 8 -> 4). Writes logs/bs.txt.
source /data/rockysison/retreat-2026/persona-basis/env.sh
stamp venv
rm -rf .venv && uv venv -q --python 3.12 .venv   # fresh: an earlier cu132 install left mismatched nvidia-* packages
# Driver 580 = CUDA 13.0: torch from the cu130 index first (PyPI default is cu132), then the rest.
uv pip install -q --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu130
uv pip install -q --python .venv/bin/python -r requirements.txt
python -c "import torch,transformers;print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__);assert torch.cuda.is_available();print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0));q=torch.randn(2,8,64,64,device=\"cuda\",dtype=torch.bfloat16);print(\"sdpa ok\",torch.nn.functional.scaled_dot_product_attention(q,q,q).isfinite().all().item())"
stamp setup_upstream; ./setup_upstream.sh
stamp smoke;          ./run_smoke.sh 2>&1 | tee logs/smoke.log | tail -1
stamp pool;           python persona_basis.py pool --n 20000 2>&1 | tee logs/pool.log
for BS in 16 8 4; do
  stamp "trial bs=$BS"
  if python persona_basis.py train --pool pool.jsonl --out trial.pt --ckpt --steps 3 --n_val 32 --eval_every 0 --bs $BS \
       2>&1 | tee logs/trial.log; then
    echo $BS > logs/bs.txt; stamp "trial OK with bs=$BS"; exit 0
  fi
  grep -qiE 'out of memory|OutOfMemoryError' logs/trial.log || { echo "trial failed, not OOM: stopping"; exit 1; }
  cp logs/trial.log logs/trial_oom_bs$BS.log
done
echo "OOM even at bs=4: stopping"; exit 1
