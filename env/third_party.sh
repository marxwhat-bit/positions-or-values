#!/usr/bin/env bash
# Clone the upstream code the samplers build on, at the commits the paper used, and apply the
# paper's patches. Run once from the repository root:  bash env/third_party.sh [model ...]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TP=$ROOT/third_party
mkdir -p "$TP"

fetch () {   # name url commit
  local name=$1 url=$2 commit=$3
  if [ ! -d "$TP/$name/.git" ]; then git clone --quiet "$url" "$TP/$name"; fi
  git -C "$TP/$name" fetch --quiet origin "$commit" || true
  git -C "$TP/$name" checkout --quiet "$commit"
  echo "$name @ $(git -C "$TP/$name" rev-parse HEAD)"
}

patch_once () {   # name patchfile
  local name=$1 p=$2
  if git -C "$TP/$name" apply --check "$p" 2>/dev/null; then
    git -C "$TP/$name" apply "$p"; echo "applied $(basename "$p")"
  elif git -C "$TP/$name" apply --reverse --check "$p" 2>/dev/null; then
    echo "already applied $(basename "$p")"
  else
    echo "patch does not apply: $p"; exit 1
  fi
}

# The LaViDa-O patch has no context lines, so check the file hash before and after applying it.
patch_lavida () {
  local f="$TP/LaViDa/llava/eval/predict_t2i_edit.py"
  local before=5b02349248fe00f076ebf4e095f0fe5fb7b36f9106a04a6628f2d71e3be28665
  local after=6245bd103ab3940db874b502448077c75e9ba52ce1c8065d5a53d004d9c033f4
  local h; h=$(sha256sum "$f" | cut -d' ' -f1)
  if [ "$h" = "$after" ]; then echo "already applied lavida_o_sampler.patch"; return; fi
  [ "$h" = "$before" ] || { echo "unexpected upstream sampler file (sha256 $h)"; exit 1; }
  git -C "$TP/LaViDa" apply --unidiff-zero "$ROOT/patches/lavida_o_sampler.patch"
  h=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$h" = "$after" ] || { echo "patched sampler has sha256 $h, expected $after"; exit 1; }
  echo "applied lavida_o_sampler.patch"
}

MODELS=${*:-maskgit mmada meissonic lavida_o}
for model in $MODELS; do
  case $model in
    maskgit)   fetch Maskgit-pytorch https://github.com/valeoai/Maskgit-pytorch.git b0b2b3cc11cffd0b159f22dc1c6e73a7e8b53db3 ;;
    mmada)     fetch MMaDA https://github.com/Gen-Verse/MMaDA.git 3cdb8709635beb29f66e4e23cd66060872ac3996 ;;
    meissonic) fetch Meissonic https://github.com/viiika/Meissonic.git a9de06ca8c02c467aec3da275605fc59380299e2
               [ -f "$ROOT/patches/meissonic_scheduler.patch" ] && patch_once Meissonic "$ROOT/patches/meissonic_scheduler.patch" ;;
    lavida_o)  fetch LaViDa https://github.com/adobe-research/LaVida-O.git e3a80df47a4c2b433a4d26ac4918b95ab083f392
               patch_lavida ;;
    amused|score) : ;;   # diffusers / transformers only
    *) echo "unknown model: $model"; exit 1 ;;
  esac
done
