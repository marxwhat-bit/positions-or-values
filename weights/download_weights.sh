#!/usr/bin/env bash
# Download the model weights and evaluation assets at the revisions the paper used.
#   bash weights/download_weights.sh [name ...]     (default: all)
# names: maskgit amused amused_sweep meissonic mmada lavida_o score
# Run after env/setup_env.sh: each name uses the Python of envs/<name>. Set PYTHON to use another
# interpreter that has huggingface_hub installed.
# Only revision-qualified lookups use the shared Hub cache. LaViDa-O has a private
# cache for implicit "main" lookups. Its decoder reuses the main download.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

get () {  # repo revision [cache_dir=DIR | local_dir=DIR | repo_type=dataset] [file pattern ...]
  "$PY" - "$@" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download

repo, revision, *rest = sys.argv[1:]
options = dict(a.split("=", 1) for a in rest if "=" in a)
patterns = [a for a in rest if "=" not in a] or None
snapshot_download(repo, revision=revision, allow_patterns=patterns, **options)
print("ok ", repo, "@", revision)
PYEOF
}

# Only write refs inside this package. Do not modify the shared Hugging Face cache.
pin_aux () {
  local repo=$1 revision=$2 required=$3
  local local_repo="$aux/models--${repo//\//--}"
  if [[ ! -s "$local_repo/snapshots/$revision/$required" ]]; then
    echo "Missing $required in $repo at $revision" >&2
    exit 1
  fi
  mkdir -p "$local_repo/refs"
  printf %s "$revision" > "$local_repo/refs/main"
}

NAMES=${*:-maskgit amused meissonic mmada lavida_o score}
for name in $NAMES; do
  PY=${PYTHON:-$ROOT/envs/$name/bin/python}
  [ -x "$(command -v "$PY")" ] || { echo "no Python at $PY: run env/setup_env.sh $name first, or set PYTHON"; exit 1; }
  case $name in
    maskgit)
      get llvictorll/Maskgit-pytorch 8513f87a4f677564b68e80c561bc3ace7ec142f6 "local_dir=$ROOT/weights/maskgit" \
          "pretrained_maskgit/MaskGIT/MaskGIT_ImageNet_256.pth" "pretrained_maskgit/VQGAN/*"
      # FID reference: ImageNet-256 training statistics released with Halton-MaskGIT.
      get llvictorll/Halton-MaskGIT b4f213da55030c94ef8bb96a32df549a2ddfaab5 "local_dir=$ROOT/data/reference" \
          "ImageNet_256_train_stats.pt" ;;
    amused|amused_sweep)
      get amused/amused-256 09b6259bf96dbe6d70a852b70812420fe02df55e ;;
    meissonic)
      get MeissonFlow/Meissonic 7ee5068bcebaaf6165e5d77c2969aa3b38e17b38
      get laion/CLIP-ViT-H-14-laion2B-s32B-b79K 1c2b8495b28150b8a4922ee1c8edee224c284c0c ;;
    mmada)   # read from the cache directory weights/mmada by maskcommit/models/mmada.py
      get Gen-Verse/MMaDA-8B-MixCoT 3ee0085f0c42541f1134aae30482954451952406 "cache_dir=$ROOT/weights/mmada"
      get showlab/magvitv2 5c3fa78f8b3523347c5cd1a4c97f3c4e96f33d5d "cache_dir=$ROOT/weights/mmada" ;;
    lavida_o)
      model=jacklishufan/LaViDa-O-v1.0
      rev=8e80560856f2ad6ea6ee711e885cdd0249290977
      aux="$ROOT/weights/lavida_aux"
      get "$model" "$rev" "local_dir=$ROOT/weights/lavida_o"
      # The upstream decoder loads the model by repository ID even with local weights.
      snapshots="$aux/models--${model//\//--}/snapshots"
      mkdir -p "$snapshots"
      if [[ ! -e "$snapshots/$rev" && ! -L "$snapshots/$rev" ]]; then
        ln -s ../../../lavida_o "$snapshots/$rev"
      fi
      if [[ ! "$snapshots/$rev" -ef "$ROOT/weights/lavida_o" ]]; then
        echo "Unexpected LaViDa-O decoder snapshot: $snapshots/$rev" >&2
        exit 1
      fi
      pin_aux "$model" "$rev" vqvae/config.json
      siglip=google/siglip-so400m-patch14-384
      rev=9fdffc58afc957d1a03a25b10dba0329ab15c2a3
      get "$siglip" "$rev" "cache_dir=$aux"
      pin_aux "$siglip" "$rev" config.json
      llada=GSAI-ML/LLaDA-8B-Instruct
      rev=08b83a6feb34df1a6011b80c3c00c7563e963b07
      get "$llada" "$rev" "cache_dir=$aux" "*.json" "*.txt" "*.model" "*.py"
      pin_aux "$llada" "$rev" tokenizer_config.json ;;
    score)
      get openai/clip-vit-base-patch32 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
      get openai/clip-vit-large-patch14 32bd64288804d66eefd0ccbe215aa642df71cc41
      get laion/CLIP-ViT-H-14-laion2B-s32B-b79K 1c2b8495b28150b8a4922ee1c8edee224c284c0c
      # COCO-30k images for the text-to-image FID reference (see scripts/build_coco_reference.py).
      get sayakpaul/coco-30-val-2014 abdde3200f533ddae5bed2438057f1f7ea2d5131 repo_type=dataset ;;
    *) echo "unknown name: $name"; exit 1 ;;
  esac
done
# The Inception-v3 weights (sha256 6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2) are
# fetched by torch-fidelity on first use from its GitHub release.
