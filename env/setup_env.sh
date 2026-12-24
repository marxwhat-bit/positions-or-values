#!/usr/bin/env bash
# Create one Python environment.
#   bash env/setup_env.sh <name> [prefix]
# names: maskgit amused meissonic mmada lavida_o score
# The paper used one environment per generator because the released model code pins
# different library versions; the pinned versions are those of the paper's main runs (see the README for exceptions).
# Requires conda (or mamba) on PATH. The environment is created at <prefix> (default: envs/<name>).
set -euo pipefail
NAME=${1:?environment name}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PREFIX=${2:-$ROOT/envs/$NAME}
REQ=$ROOT/env/requirements/$NAME.txt
[ -f "$REQ" ] || { echo "unknown environment: $NAME"; exit 1; }
case $NAME in
  maskgit|mmada)          PY=3.11; IDX=cu128 ;;
  amused|meissonic|score) PY=3.10; IDX=cu128 ;;
  lavida_o)               PY=3.10; IDX=cu124 ;;
esac
conda create -y -p "$PREFIX" "python=$PY"
PIP="$PREFIX/bin/python -m pip"
$PIP install --upgrade "pip<25"
# Torch first, from the matching PyTorch index, so that the CUDA build is the one the paper used.
TORCH_PINS=$(grep -E '^(torch|torchvision)==' "$REQ" | tr '\n' ' ')
$PIP install --index-url "https://download.pytorch.org/whl/$IDX" $TORCH_PINS
grep -vE '^(torch|torchvision)==' "$REQ" > "$PREFIX/requirements.rest.txt"
$PIP install -r "$PREFIX/requirements.rest.txt"
case $NAME in
  lavida_o)
    $PIP install --no-build-isolation flash_attn==2.7.4.post1
    $PIP install -e "$ROOT/third_party/LaViDa" ;;
esac
# Blackwell GPUs (sm_120) need a cu128 build; check the architecture list once.
"$PREFIX/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "archs", torch.cuda.get_arch_list() if torch.cuda.is_available() else "no GPU visible")
PY
echo "environment ready: $PREFIX"
