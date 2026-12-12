#!/bin/bash
# Run once on a fresh Runpod pod (PyTorch template). Installs deps and caches the model.
set -euo pipefail
cd "$(dirname "$0")/.."
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pip install -q --break-system-packages "transformers>=4.51" accelerate
python -c "from transformers import AutoModelForCausalLM, AutoTokenizer as T; T.from_pretrained('Qwen/Qwen3-0.6B'); AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B'); print('model cached')"
nvidia-smi --query-gpu=name,memory.total --format=csv
