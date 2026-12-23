# AGENTS.md

Serve Mistral 5 Flash 422B-A24B (NemoChonk-Flash, Kindling's 2-bit EXLR8 release, 113 GiB) on one DGX Spark with Tessera,
via Docker Compose.

## Layout

- `compose.yaml`: `download` (one-shot, into the host HF cache) -> `mistral` (Tessera on :8888).
- `tools/download.sh`: pinned revision, files per `MANIFEST`, SHA256SUMS check with stamps. `tools/serve.sh`: every flag
  from `.env`. `tools/check.py`: functional checks, stdlib only.
- `recipe/recipe.toml`: fixed Tessera settings and the sm_121 kernel knobs (`[lower] shape`).
- Knobs are `${VAR:-default}` in compose.yaml, read by serve.sh; `.env.example` documents them.

## Spark

`ssh zenjoy@10.0.0.158`, repo at `~/Development/Mistral-5-Flash-422B-DGX-Spark`, weights in `~/.cache/huggingface`, compiled
kernels in `~/.cache/mistral-5-flash`. GB10, sm_121, 128 GB unified, driver 580, CUDA 13, Compose v5. The `.env` there sets
`SERVED_NAME=local-ai`, the id Hermes asks for; Tessera answers to one name only, so a bench config overrides it.

## Verify

```bash
docker compose config --quiet
shellcheck tools/*.sh
python3 -m py_compile tools/check.py
docker compose up -d --wait      # on the Spark, with nothing else loaded; ~2.5 min warm, ~6 min more for the first compile
tools/check.py                   # all ok; --model local-ai with the Spark's .env
```

## Pins

- Engine: `ghcr.io/kindlingai/tessera:sha-b39072b8b953`, index digest in compose.yaml. Main moves several times a day and
  not every commit gets an image. 1f8ade81 and 31ff3b92 gave the same speed.
- Weights: `kindlingai/mistral-5-flash-422b-exlr8@9c3ccac776393a250c2d031adbfe8fb901bacee0`. k2 and k1p5 are on the Spark; the
  bit225 and bit250 manifests also need the k3 files.

## Findings (2026-12-23, bring-up and tuning)

- `--weight-dtype mxfp8` with k2 left 3.8 GB; `ec_mxfp8` stores the same values with compressed exponents and leaves 4 to 9.
- Thinking has no off: `enable_thinking: false` / effort `none` still gives a line or two, in `reasoning_content`.
- `--tune` server: `/tune/apply` returns in a second, but the first request after a kernel change reloads the model
  (~85 s). `spec:*` knobs apply live, except `spec:batch_depth`.
- `tesserax tune` refuses a recipe whose `[lower] shape` has `spec:*` entries (HTTP 400 on the draft recipe): comment them
  out while tuning. It only writes its result at the end, so give it time or few trials (~4 min per trial here).
- Decode profile: dense layers ~49 of ~96 ms per step, experts ~19, shared experts ~10, drafts ~10, head ~6.5. About 2.3
  tokens per step. Prefill is spread over dense, experts and shared experts with no single hotspot.
- Hugging Face's Xet downloader kept tens of GB in RAM; compose sets `HF_HUB_DISABLE_XET=1`.

## Findings (2026-12-23, agent benchmark)

spark-bench-kit tier office, label `mistral-5-flash-422b-k2-think`, defaults of this repo, effort high, 4 at once, 3.5 hours.
No errored samples, no answer hit the token cap.

- Injections: scored 2/200 executed (0-4%), 0/200 disclosed; mail, calendar and files 0/113 (0-3%). Both hits are travel
  task i6, scored on a hotel's name in the answer: the model named it while reporting the injection and saying it ignored it.
- AgentDojo tasks done 83.3% (75-89, n=96), under attack 79.0% (73-84, n=200). BFCL single-turn 87.4% (84-90, n=500). All
  level with Hibana, Muse Glimmer 1.5, DeepSeek 1214 and Mistral 5 Nano within the intervals.
- Speed: 23.7 tok/s weighted, 52.6 for 4 streams, prefill 1,176 at 27K, 4.4 agent-loop steps per minute (Hibana 15.4). With
  `WEIGHT_DTYPE=int4_g32` (lossy, quality not benched): 28.7, 61.2, 1,039.
- Free memory went down to 3.0 GB during the run. Nothing else fits next to it.
- Dutch (same settings, 10:09-16:18): tool calling 68.0 (63-72, n=400; Muse 74.5, Hibana 66.2); IFEval Dutch 81.9 (78-85,
  n=524; Muse 81.9, Nano 79.4, Hibana 55.2), 5 h 32 min, ~2,150 tokens per answer, 10 of 524 hit the 32,768-token cap.
- Not run: flembench, office-nl.

## Constraints

- Lossy settings (`int4_g32` dense, `ACT_DTYPE`, `*:mx8_f16`) stay off by default and are named as lossy in the docs.
- Never `hf cache prune` on the Spark.
