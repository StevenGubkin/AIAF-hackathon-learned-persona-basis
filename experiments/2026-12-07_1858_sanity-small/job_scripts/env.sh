# Sourced by every job. Everything lives on /data (the 1.1 TB /home is shared and 67% full).
set -euo pipefail
RUN=/data/rockysison/retreat-2026/persona-basis/repo
cd "$RUN"
export HF_HUB_CACHE=/data/cache/huggingface/hub   # shared cluster cache; has both Olmo-3 models at the pinned revisions
export HF_HOME=/data/rockysison/hf                # everything else (oasst1 dataset); persona_basis.py would default to ~/.cache
export UV_CACHE_DIR=/data/rockysison/uv-cache UV_PYTHON_INSTALL_DIR=/data/rockysison/uv-python
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# The cluster image has system cuDNN 9.15 in /lib/x86_64-linux-gnu; pip torch ships cuDNN 9.24. Without this the loader
# mixes the two and cuDNN SDPA fails (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED).
export LD_LIBRARY_PATH="$RUN/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$RUN/.venv/bin:$HOME/.local/bin:$PATH"
mkdir -p logs
echo "== $SLURM_JOB_NAME job $SLURM_JOB_ID on $(hostname) at $(date '+%F %T %Z'), repo $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# GPU memory trace for the record: logs/gpumem_<job>.csv (time, MiB used), every 15 s
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 15 > "logs/gpumem_${SLURM_JOB_NAME}.csv" 2>/dev/null &
stamp () { echo "== $1 at $(date '+%F %T')"; }
