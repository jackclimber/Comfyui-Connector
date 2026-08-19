"""WeeTodd H3 Latent Saver — standalone node for the DiT machine (stock ComfyUI).

Copy this single file into ``ComfyUI/custom_nodes/`` on the machine that runs
the H3 DiT. After sampling, wire the DiT's output latents into this node. It
writes a safetensors payload into this instance's **output** folder and
registers it in the prompt history, so an orchestrator (e.g. the Streamlit
app) can locate it via ``GET /history/{prompt_id}`` and download it via
``GET /view``, then ship it to the Mac for VAE decoding with the
"WeeTodd H3 Latents Receiver" node.

Only torch + safetensors are required — both ship with stock ComfyUI.

Expected tensor layouts (the MiniMax H3 synchronized latent contract):
- video: (1, C, T, H, W) in the sampler's normalized latent space
- audio: (1, C, T)       in the sampler's normalized latent space (optional)
"""

from __future__ import annotations

import json
import os
import socket
import time

import torch

import folder_paths


def _extract_tensor(value) -> torch.Tensor:
    """Accept a ComfyUI LATENT dict ({'samples': tensor}) or a bare tensor."""
    if isinstance(value, dict):
        for key in ("samples", "latents", "video", "audio"):
            if key in value and isinstance(value[key], torch.Tensor):
                return value[key]
        raise ValueError(
            f"LATENT dict has no tensor under samples/latents/video/audio; "
            f"keys: {sorted(value.keys())}"
        )
    if isinstance(value, torch.Tensor):
        return value
    raise ValueError(f"Expected a LATENT dict or tensor; got {type(value).__name__}.")


class WeeToddH3LatentSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_latents": ("LATENT",),
                "filename_prefix": (
                    "STRING",
                    {"default": "weetodd_h3_latents"},
                ),
                "num_frames": (
                    "INT",
                    {
                        "default": 124,
                        "min": 1,
                        "max": 4096,
                        "tooltip": "Pixel frames the video latents decode to (24 fps).",
                    },
                ),
                "width": ("INT", {"default": 640, "min": 32, "max": 1920}),
                "height": ("INT", {"default": 384, "min": 32, "max": 1920}),
                "float_dtype": (
                    ["float16", "float32"],
                    {"default": "float16"},
                ),
            },
            "optional": {
                "audio_latents": ("LATENT",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("save_info",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "WeeTodd/network"
    DESCRIPTION = (
        "Save synchronized H3 DiT output latents as a safetensors payload in "
        "this instance's output folder, registered in prompt history for "
        "remote pickup. Decode them on the MLX machine with the WeeTodd H3 "
        "Latents Receiver."
    )

    def save(
        self,
        video_latents,
        filename_prefix,
        num_frames,
        width,
        height,
        float_dtype,
        audio_latents=None,
    ):
        from safetensors.torch import save_file

        dtype = getattr(torch, float_dtype)
        video = _extract_tensor(video_latents).detach().cpu()
        if video.dim() == 4:
            video = video.unsqueeze(0)
        if video.dim() != 5:
            raise ValueError(
                f"H3 video latents must have shape (1, C, T, H, W); got "
                f"{tuple(video.shape)}."
            )
        tensors = {"video": video.to(dtype).contiguous()}
        if audio_latents is not None:
            audio = _extract_tensor(audio_latents).detach().cpu()
            if audio.dim() == 2:
                audio = audio.unsqueeze(0)
            if audio.dim() != 3:
                raise ValueError(
                    f"H3 audio latents must have shape (1, C, T); got "
                    f"{tuple(audio.shape)}."
                )
            tensors["audio"] = audio.to(dtype).contiguous()

        metadata = {
            "payload_version": 1,
            "source": "WeeToddH3LatentSave",
            "source_host": socket.gethostname(),
            "created_unix": time.time(),
            "num_frames": int(num_frames),
            "width": int(width),
            "height": int(height),
            "fps": 24,
            "sample_rate": 32000,
            "float_dtype": float_dtype,
            "audio_present": "audio" in tensors,
            "tensors": {
                name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                for name, tensor in tensors.items()
            },
        }

        prefix = "".join(
            ch for ch in str(filename_prefix).strip() if ch.isalnum() or ch in "-_"
        ) or "weetodd_h3_latents"
        subfolder = "weetodd"
        output_dir = os.path.join(folder_paths.get_output_directory(), subfolder)
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{prefix}.safetensors"
        target = os.path.join(output_dir, filename)
        counter = 1
        while os.path.exists(target):
            filename = f"{prefix}_{counter:04d}.safetensors"
            target = os.path.join(output_dir, filename)
            counter += 1

        save_file(
            tensors,
            target,
            metadata={"weetodd_h3_latents": json.dumps(metadata, sort_keys=True)},
        )
        payload_bytes = os.path.getsize(target)
        info = {
            "status": "saved",
            "filename": filename,
            "subfolder": subfolder,
            "type": "output",
            "payload_bytes": payload_bytes,
            "payload_megabytes": round(payload_bytes / (1024 * 1024), 3),
            **metadata,
        }
        return {
            "ui": {
                "latents": [
                    {"filename": filename, "subfolder": subfolder, "type": "output"}
                ]
            },
            "result": (json.dumps(info, indent=2, sort_keys=True),),
        }


NODE_CLASS_MAPPINGS = {
    "WeeToddH3LatentSave": WeeToddH3LatentSave,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WeeToddH3LatentSave": "WeeTodd H3 Latent Saver (for remote pickup)",
}
