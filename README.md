# WeeTodd-Network

Send the conditioning produced by **WeeTodd H3 Text Encode (Qwen3-VL)** (from
[WeeTodd-Nodes]) to a ComfyUI instance running on another computer on your
network.

Two halves:

| Piece | Runs on | File |
| --- | --- | --- |
| Sender nodes | This machine (the Mac with WeeTodd-Nodes / MLX) | `sender.py` (auto-loaded from this folder) |
| Receiver node | The remote machine (stock ComfyUI, e.g. a CUDA box) | `receiver_for_remote/weetodd_h3_conditioning_receiver.py` |

## Install

**On this machine** — this folder already lives in `ComfyUI/custom_nodes/`.
Restart ComfyUI and the nodes appear under **WeeTodd → network**.

**On the remote machine** — copy the single file
`receiver_for_remote/weetodd_h3_conditioning_receiver.py` into that machine's
`ComfyUI/custom_nodes/` directory and restart it. It only needs torch and
safetensors (already part of any ComfyUI install); it does **not** need
WeeTodd-Nodes or MLX.

**Important:** the remote ComfyUI must accept LAN connections. Start it with:

```
python main.py --listen 0.0.0.0
```

and make sure port 8188 (or whatever you use) is allowed through its firewall.

## Usage

1. On this machine, wire
   `WeeTodd H3 Text Encode (Qwen3-VL) → conditioning → WeeTodd H3 Conditioning → Remote ComfyUI`.
2. Set `host` to the remote computer's LAN IP (e.g. `192.168.1.42`) and `port`
   to its ComfyUI port (default 8188).
3. Queue the workflow. The node serializes `embeddings` + `token_tags` (plus
   `condition_video_rows` / `condition_audio_rows` when present) to a
   safetensors payload and uploads it into the remote instance's
   `input/weetodd/` folder via ComfyUI's `/upload/image` API. The
   `transfer_info` output reports payload size, timings, and the remote path.
4. On the remote machine, add **WeeTodd H3 Conditioning Receiver**, pick the
   uploaded file (press `R` to refresh the file list after the first upload),
   and use its outputs.

### What the receiver emits

- `conditioning` — standard ComfyUI `CONDITIONING` (`[[tensor(1, T, D), extras]]`).
  These are MiniMax H3 Qwen3-VL embeddings, **not** CLIP/T5 embeddings, so they
  will not drive SD/SDXL/Flux samplers; use them with nodes that understand H3
  conditioning or your own custom pipeline.
- `embeddings`, `token_tags` — raw torch tensors for custom nodes.
- `prompt`, `metadata_json` — the original prompt and the transfer manifest
  (task, token count, dtypes, shapes, source host, timestamp).

### Precision

MLX bf16 embeddings can't be stored in numpy directly, so the sender goes
through float32 and stores either `float16` (default, half the bytes; ~1e-3
round-off vs bf16 source) or `float32` (lossless for bf16 sources). A typical
text-only payload is a few MB and transfers in well under a second on gigabit
LAN.

### No-HTTP fallback

**WeeTodd H3 Conditioning → File** writes the identical payload to a local
path instead — point it at a synced/NFS/SMB folder if you'd rather not open
the remote API. The receiver can load it from anywhere under the remote's
`input/` directory.

## Split pipeline (Streamlit orchestrator)

The `orchestrator/` folder contains a Streamlit app that runs the full
three-workflow split pipeline: encode on this Mac → DiT sampling on the remote
box → VAE decode + publish back on this Mac. New nodes supporting it:

- **WeeTodd H3 Latents Receiver** (this machine) — rebuilds
  `WEETODD_H3_LATENTS` from an uploaded safetensors payload so the local
  `H3 Decode Video/Audio VAE` nodes accept it.
- **WeeTodd H3 Latent Saver** (remote machine,
  `receiver_for_remote/weetodd_h3_latent_saver.py`) — saves DiT output
  latents into the remote's output folder, registered in prompt history for
  pickup.

See `orchestrator/README.md` for setup, keep-warm settings, and the latent
shape contract.

[WeeTodd-Nodes]: ../WeeTodd-Nodes
