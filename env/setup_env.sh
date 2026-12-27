#!/usr/bin/env bash
# bash env/setup_env.sh <name> [prefix]
# Create a separate environment for each generator or for scoring.
set -euo pipefail
NAME=${1:?environment name}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PREFIX=${2:-$ROOT/envs/$NAME}
case "$NAME" in
  maskgit|mmada)                        PY=3.11; IDX=cu128 ;;
  amused|amused_sweep|meissonic|score) PY=3.10; IDX=cu128 ;;
  lavida_o)                            PY=3.10; IDX=cu124 ;;
  *) echo "unknown environment: $NAME" >&2; exit 1 ;;
esac
REQ="$ROOT/env/requirements/$NAME.txt"
if command -v conda >/dev/null; then MANAGER=conda
elif command -v mamba >/dev/null; then MANAGER=mamba
else echo 'Install conda or mamba first.' >&2; exit 1
fi
"$MANAGER" create -y -p "$PREFIX" "python=$PY" pip
pip_cmd=("$PREFIX/bin/python" -m pip)
"${pip_cmd[@]}" install --upgrade "pip<25" "setuptools<81" wheel packaging
# Install PyTorch first from the matching CUDA wheel index.
mapfile -t torch_pins < <(grep -E '^(torch|torchvision)==' "$REQ")
"${pip_cmd[@]}" install --index-url "https://download.pytorch.org/whl/$IDX" "${torch_pins[@]}"
# Keep the torch pins as constraints when resolving the rest of the environment.
"${pip_cmd[@]}" install -r "$REQ"
if [[ "$NAME" == lavida_o ]]; then
    "${pip_cmd[@]}" install --no-build-isolation flash_attn==2.7.4.post1
    "${pip_cmd[@]}" install -e "$ROOT/third_party/LaViDa"
fi
"${pip_cmd[@]}" check
"$PREFIX/bin/python" - "$NAME" "$IDX" <<'PY'
import sys
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "archs", torch.cuda.get_arch_list() if torch.cuda.is_available() else "no GPU visible")
if "cu" + str(torch.version.cuda).replace(".", "") != sys.argv[2]:
    raise SystemExit("PyTorch was installed for a different CUDA release")
if sys.argv[1] in {"amused", "amused_sweep", "maskgit", "score"}:
    from cleanfid.resize import make_resizer
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
if sys.argv[1] in {"amused", "amused_sweep"}:
    from diffusers import AmusedPipeline
PY
echo "environment ready: $PREFIX"
