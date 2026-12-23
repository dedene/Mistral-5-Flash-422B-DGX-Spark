# Mistral 5 Flash 422B on a single DGX Spark (Tessera, Docker Compose)

Serves [kindlingai/mistral-5-flash-422b-exlr8](https://huggingface.co/kindlingai/mistral-5-flash-422b-exlr8), Kindling's
2-bit EXLR8 quantization of Mistral 5 Flash (NemoChonk-Flash-422B-A24B), through their
[Tessera](https://github.com/kindlingai/tessera) engine as an OpenAI-compatible API on :8888. One command. The model is
a mixture of experts with 24B active parameters, a hybrid of linear attention (GDP, 40 layers) and sparse MQA (12
layers), a 1M-token window, and its own 3-token draft head (MTP).

Kindling publishes settings for two and four Sparks. This recipe fits the model on one, and it is a tight fit.

**Hardware:** DGX Spark (GB10, sm_121, aarch64), driver 580, CUDA 13, Docker + NVIDIA Container Toolkit, Compose v2.
About 120 GB of free disk. The server takes about 115 GB of the 121.6 GiB unified memory: stop other models first, and
expect 4 to 9 GB to be left while it runs.

## Quickstart

```bash
git clone https://github.com/dedene/Mistral-5-Flash-422B-DGX-Spark.git
cd Mistral-5-Flash-422B-DGX-Spark
docker compose up -d --wait      # downloads and checks 113 GiB; the first start compiles kernels for ~6 min, later ones take ~2.5
tools/check.py                   # all ok
docker compose down
```

```bash
curl http://localhost:8888/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "mistral-5-flash",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}]
}'
```

The model thinks by default (effort `high`), and the reasoning comes back in `message.reasoning_content`. Per request,
`reasoning_effort` takes `low`, `high`, `max` or `none`. There is no real off: with `none`, or
`chat_template_kwargs: {"enable_thinking": false}`, it still writes a line or two of reasoning first.

## How it is put together

- **compose.yaml**: a one-shot `download` service, then the server on Kindling's own Tessera image, pinned by digest.
- **tools/download.sh**: the pinned revision, only the files the chosen expert width needs, checked against the
  release's SHA256SUMS.
- **tools/serve.sh**: every engine flag that `.env` can change.
- **recipe/recipe.toml**: the fixed engine settings: fp8 KV (the model's own format), direct reads, Mistral's sampling
  values, and the kernel settings for sm_121.
- **tools/check.py**: functional checks: thinking, tool call and round trip, streaming, Dutch.

## Configuration

Copy `.env.example` to `.env` and uncomment what you change.

| Variable | Default | Meaning |
|---|---|---|
| `MANIFEST` | k2 | expert width: `k2` (2 bit) or `k1p5` (1.5 bit): 20 GB less memory, 2% faster |
| `WEIGHT_DTYPE` | ec_mxfp8 | format of the attention and dense weights. `mxfp8` gives the same answers and needs 1.5 GB more; `int4_g32` is 20% faster and lossy |
| `HEAD_DTYPE` | int4_g32 | output head, Kindling's setting; or `mxfp8` |
| `MTP` | 3 | draft tokens per step from the model's own head, 0-3 or `auto`; drafts are verified |
| `CONTEXT` | 262144 | KV pool in tokens, shared by all slots; one request can use all of it |
| `PARALLEL` | 4 | concurrent sequences; spark-bench-kit runs 4 |
| `PREFILL_ROWS` | 2048 | prompt tokens per prefill step; 4096 gains nothing here and leaves 2 GB free |
| `ACT_DTYPE` | (empty) | `moe=int8,dense=int8` rounds activations during prefill: 8% faster at 32K, lossy |
| `SHAPES` | (empty) | extra Tessera kernel knobs, `kernel:knob=n[,rows=a..b][,chip=sm_121]` |
| `ENABLE_THINKING` | 1 | what a request that doesn't say gets: 1 (= high), 0, `low`, `high`, `max` |
| `SERVED_NAME` | mistral-5-flash | model id; Tessera answers to this one name only |
| `HOST` `PORT` | 0.0.0.0 8888 | listen address |
| `API_KEY` | (empty) | bearer token, when set |
| `RESTART` | no | `unless-stopped` to survive reboots |
| `TUNE` | 0 | 1 opens Tessera's tuning endpoints; only while tuning |
| `TESSERA_IMAGE` `MODEL_ID` `MODEL_REVISION` | pinned | engine and checkpoint |
| `HF_CACHE` `KERNEL_CACHE` | ~/.cache/huggingface, ~/.cache/mistral-5-flash | host paths |
| `HF_TOKEN` | (empty) | only if the repo becomes gated |

## Speed tuning

Decode over the same fixed prompts (code, English and Dutch prose; 320 tokens; mostly temperature 0), prefill on fresh
prompts. One server at a time, 23 December 2026.

| Setting | 1 stream | 4 streams | Prefill 8K | Prefill 32K | Memory left |
|---|---:|---:|---:|---:|---:|
| **k2, `ec_mxfp8` (default)** | **22.4 tok/s** | **52.9** | **1,092** | **1,169** | **3.9 GB** |
| same, `PREFILL_ROWS=4096` | 22.0 | 51.6 | 1,109 | 1,181 | 2.1 GB |
| same, `ACT_DTYPE=moe=int8,dense=int8` (lossy prefill) | not measured | not measured | 1,180 | 1,263 | 4.7 GB |
| k2, `int4_g32` (lossy) | 26.5 | 60.4 | 1,003 | 1,043 | 8.2 GB |
| `k1p5`, `ec_mxfp8` (smaller experts) | 22.5 | 55.8 | 1,121 | 1,190 | 24.0 GB |
| `k1p5`, `int4_g32` (lossy) | 26.9 | 64.8 | 1,017 | 1,051 | 28.3 GB |

What didn't matter: every draft setting (draft mode, depth, n-gram suffixes, coupled sampling: all
21.7 to 22.8 tok/s, where the same setting run twice gave 22.2 and 22.8), the shared-expert and L2 kernel knobs, and an hour of Tessera's own
`tesserax tune`, limited to changes that keep the output, which accepted none of its 17 trials. The time goes into
reading weights: about half of every decode step is the dense layers, and that is why only a smaller dense format helps.
The 4-bit and int8 rows round further than the release's own formats. I haven't measured what that costs in quality.

## Notes

- Port 8888 is the same as the other recipes in this series: stop the one that runs first.
- The API is open on the LAN unless you set `API_KEY`.
- Under memory pressure the kernel ends this server before anything else (`oom_score_adj`).

## Credits

- Mistral AI for the model, under the Mistral 5 Ecosystem Open-Weight License (`LICENSE.md` in the release).
- [Kindling](https://github.com/kindlingai) for Tessera and the EXLR8 quantization, and @sethforprivacy for the two- and four-Spark
  measurements their settings come from.

## License

MIT for this repo. The weights stay under their own licence.
