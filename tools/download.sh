#!/usr/bin/env bash
# Fetch the pinned EXLR8 release into the Hugging Face cache: the shared files plus the expert widths of the
# manifests in MANIFESTS (k1p5, k2). The vision tower and the other widths stay on the Hub (the release is 293 GB).
# Every expert, dense and manifest file is then checked once against the release's SHA256SUMS.
# hf download resumes and skips complete files, so a later start is a quick no-op.
set -euo pipefail

include=(--include README.md --include LICENSE.md --include SHA256SUMS --include params.json --include tekken.json
  --include 'manifests/*' --include dense/exlr8-dense.safetensors --include dense/exlr8-vocab.safetensors
  --include dense/exlr8-mtp.safetensors --include 'experts/*.index.safetensors' --include 'experts/*.k6.safetensors')
for m in ${MANIFESTS:-${MANIFEST:-k2}}; do
  case $m in
    k1p5 | k2 | k3) include+=(--include "experts/*.$m.safetensors") ;;
    bit225 | bit250 | bit275) include+=(--include 'experts/*.k2.safetensors' --include 'experts/*.k3.safetensors') ;;
    *) echo "download.sh: unknown manifest '$m' (k1p5, k2, k3, bit225, bit250, bit275)" >&2; exit 2 ;;
  esac
done

uvx --from "huggingface_hub==2.7.0" hf download "$MODEL_ID" --revision "$MODEL_REVISION" "${include[@]}"

repo="${HF_HOME:-/root/.cache/huggingface}/hub/models--${MODEL_ID//\//--}"
snap="$repo/snapshots/$MODEL_REVISION"
stamps="$repo/.verified-$MODEL_REVISION"
touch "$stamps"
cd "$snap"
todo=$(mktemp)
while read -r sum file; do
  file=${file#\*}; file=${file#./}
  if [[ -e $file ]] && ! grep -qxF "$sum  $file" "$stamps"; then echo "$sum  $file" >>"$todo"; fi
done <SHA256SUMS
if [[ -s $todo ]]; then
  echo "checking $(wc -l <"$todo") files against SHA256SUMS"
  export stamps
  # shellcheck disable=SC2016
  xargs -P 8 -d '\n' -I{} bash -c 'echo "$1" | sha256sum --quiet -c - && echo "$1" >>"$stamps"' _ {} <"$todo"
fi
echo "weights ready: $snap"
exit 0
