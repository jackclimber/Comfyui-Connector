# WeeTodd H3 split-pipeline orchestrator

A Streamlit app that drives the three-workflow split pipeline:

1. **Encode (Mac, MLX)** — `WeeTodd H3 Text Encode (Qwen3-VL)` →
   `WeeTodd H3 Conditioning → File` (path is injected by the app).
2. **DiT (remote CUDA box)** — `WeeTodd H3 Conditioning Receiver` → your DiT
   sampler → `WeeTodd H3 Latent Saver (for remote pickup)`.
3. **Decode (Mac, MLX)** — `WeeTodd H3 Latents Receiver` →
   `H3 Decode Video VAE` + `H3 Decode Audio VAE` → `H3 Publish Video + Audio`.

## Setup

```bash
pip install streamlit requests
streamlit run app.py
```

Both ComfyUI instances must be reachable from the machine running Streamlit,
and any instance on another computer must be started with `--listen 0.0.0.0`.

Build each workflow in ComfyUI, then export with **Save (API format)** (enable
dev mode in ComfyUI settings) and upload the three JSONs in the sidebar.

## Keeping the encoder and VAEs warm

- Stage 1: the app sets `unload_after_encode=False` on the encode node when
  "keep encoder warm" is checked.
- Stage 3: set `unload_after_decode=False` on both decode nodes *in the
  workflow before exporting*, and use the separate Decode → Publish nodes, not
  **H3 Direct Publish Latents** (it always unloads the VAEs).
- Keep the Generation Config's `memory_mode` at `normal` — `low_memory_bf16`
  force-releases every other stage.

## What the app injects per run

| Workflow | Node | Injected input |
| --- | --- | --- |
| Encode | `WeeToddH3TextEncode` | `prompt`, `unload_after_encode` |
| Encode | `WeeToddH3ConditioningSaveLocal` | `path` → `output/streamlit/<run>_cond.safetensors` |
| DiT | `WeeToddH3ConditioningReceive` | `file` → `weetodd/<run>_cond.safetensors` |
| DiT | `WeeToddH3LatentSave` | `filename_prefix` → `<run>_latents` |
| Decode | `WeeToddH3LatentsReceive` | `file` → `weetodd/<run>_latents.safetensors` |
| Decode | `WeeToddH3PublishVideoAudio` | `filename_prefix` → `streamlit/<run>` |

Everything else in your workflows is left untouched.

## Latent contract for the DiT stage

The Latent Saver stores whatever your CUDA H3 implementation emits, but the
Mac-side decode expects the MiniMax H3 synchronized contract, in the
sampler's **normalized** latent space:

- video: `(1, C, T, H, W)`
- audio: `(1, C, T)` — optional; omit it and only video decode will work
- 24 fps video, 32 kHz audio; set `num_frames`/`width`/`height` on the saver
  to match your generation config (e.g. 124 frames for a 5 s clip).
