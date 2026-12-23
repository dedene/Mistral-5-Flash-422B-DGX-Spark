#!/usr/bin/env bash
# Start Tessera on the pinned EXLR8 release. Every engine flag that .env can change is built here; the fixed ones are
# in recipe/recipe.toml. Extra arguments are passed on to `tesserax serve`.
set -euo pipefail

die() { echo "serve.sh: $1" >&2; exit "${2:-2}"; }

model="${HF_HOME:-/root/.cache/huggingface}/hub/models--${MODEL_ID//\//--}/snapshots/$MODEL_REVISION"
[[ -f $model/manifests/exlr8-manifest-$MANIFEST.json ]] || die "no $MANIFEST manifest in $model" 3
[[ $CONTEXT =~ ^[0-9]+$ && $PARALLEL =~ ^[0-9]+$ && $PREFILL_ROWS =~ ^[0-9]+$ ]] || die "CONTEXT, PARALLEL and PREFILL_ROWS must be numbers"
[[ $MTP =~ ^([0-3]|auto)$ ]] || die "MTP must be 0-3 or auto"

# CONTEXT is the KV pool all slots share; one request can use at most the model's 1,048,576 tokens of it.
window=$((CONTEXT < 1048576 ? CONTEXT : 1048576))
case $ENABLE_THINKING in
  1) effort=high ;; # Mistral's default
  0) effort=none ;;
  low | high | max | none) effort=$ENABLE_THINKING ;;
  *) die "ENABLE_THINKING must be 1, 0, low, high or max" ;;
esac

args=(--host "$HOST" --port "$PORT" --served-model-name "$SERVED_NAME" --manifest "$MANIFEST"
  --weight-dtype "$WEIGHT_DTYPE" --head-dtype "$HEAD_DTYPE" --kv-cache-tokens "$CONTEXT" --max-model-len "$window"
  --slots "$PARALLEL" --max-batch-rows "$PREFILL_ROWS" --default-reasoning-effort "$effort")
[[ $MTP != 0 ]] && args+=(--mtp "$MTP")
[[ -n $API_KEY ]] && args+=(--api-key "$API_KEY")
[[ $TUNE == 1 ]] && args+=(--tune)
[[ -n $ACT_DTYPE ]] && args+=(--act-dtype "$ACT_DTYPE")
for s in $SHAPES; do args+=(--shape "$s"); done

echo "serve.sh: $MANIFEST, dense $WEIGHT_DTYPE, head $HEAD_DTYPE, $PARALLEL slots, KV pool $CONTEXT, MTP $MTP, effort $effort, prefill activations ${ACT_DTYPE:-default}, shapes: ${SHAPES:-recipe only}"
exec tesserax --recipe /recipe --model "$model" serve "${args[@]}" "$@"
