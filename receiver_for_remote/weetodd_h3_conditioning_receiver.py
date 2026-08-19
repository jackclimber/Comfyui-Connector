"""WeeTodd H3 Conditioning Receiver — standalone node for a stock ComfyUI.

Copy this single file into ``ComfyUI/custom_nodes/`` on the RECEIVING machine
(the one the WeeTodd-Network sender uploads to). It has no dependency on
WeeTodd-Nodes, MLX, or Apple silicon — only torch, safetensors, and ComfyUI
itself, all of which a stock install already has.

It loads the ``.safetensors`` payload that "WeeTodd H3 Conditioning → Remote
ComfyUI" placed in this instance's input folder and exposes:

- ``conditioning``: the embeddings wrapped in ComfyUI's standard CONDITIONING
  list format ``[[tensor(1, tokens, dim), {...}]]``. Note these are MiniMax H3
  Qwen3-VL embeddings — they are NOT compatible with SD/SDXL/Flux samplers,
  which expect CLIP/T5 embeddings. Use them with nodes that understand H3
  conditioning or with your own custom pipeline.
- ``embeddings`` / ``token_tags``: the raw torch tensors, batched, for custom
  downstream nodes.
- ``prompt`` and ``metadata_json``: the original prompt text and the full
  transfer manifest.
"""

from __future__ import annotations

import hashlib
import json
import os

import torch

import folder_paths

_EXTENSION = ".safetensors"


def _input_directory() -> str:
    return folder_paths.get_input_directory()


def _list_payload_files() -> list[str]:
    """Relative paths of every .safetensors file under the input directory."""
    root = _input_directory()
    found: list[str] = []
    for current, _dirs, files in os.walk(root):
        for name in files:
            if not name.lower().endswith(_EXTENSION):
                continue
            relative = os.path.relpath(os.path.join(current, name), root)
            found.append(relative.replace(os.sep, "/"))
    return sorted(found) or ["(no .safetensors files in input folder yet)"]


def _resolve(file: str) -> str:
    root = os.path.abspath(_input_directory())
    path = os.path.abspath(os.path.join(root, file))
    if os.path.commonpath([root, path]) != root:
        raise ValueError("Payload path escapes the input directory.")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No conditioning payload at {path}. Run the WeeTodd-Network sender "
            "first, then refresh this node's file list (R key)."
        )
    return path


class WeeToddH3ConditioningReceive:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file": (
                    _list_payload_files(),
                    {
                        "tooltip": (
                            "A .safetensors conditioning payload in this "
                            "instance's input folder, uploaded by the "
                            "WeeTodd-Network sender node."
                        )
                    },
                ),
                "cast_to": (
                    ["keep", "float16", "bfloat16", "float32"],
                    {
                        "default": "keep",
                        "tooltip": "Optionally cast floating tensors after loading.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "H3_EMBEDDINGS", "H3_TOKEN_TAGS", "STRING", "STRING")
    RETURN_NAMES = ("conditioning", "embeddings", "token_tags", "prompt", "metadata_json")
    FUNCTION = "load"
    CATEGORY = "WeeTodd/network"
    DESCRIPTION = (
        "Load H3 Qwen3-VL conditioning transferred from another ComfyUI by the "
        "WeeTodd-Network sender. Emits standard CONDITIONING plus the raw "
        "tensors and transfer metadata."
    )

    @classmethod
    def IS_CHANGED(cls, file, **_kwargs):
        try:
            path = _resolve(file)
        except (FileNotFoundError, ValueError):
            return float("nan")
        digest = hashlib.sha256()
        stat = os.stat(path)
        digest.update(f"{stat.st_mtime_ns}:{stat.st_size}".encode())
        return digest.hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, file, **_kwargs):
        # The dropdown is snapshotted when the page loads; files uploaded later
        # are still valid, so accept anything that resolves inside input/.
        if file.startswith("(no .safetensors"):
            return "Upload a conditioning payload first, then refresh (R)."
        try:
            _resolve(file)
        except (FileNotFoundError, ValueError) as error:
            return str(error)
        return True

    def load(self, file, cast_to):
        from safetensors.torch import load_file

        path = _resolve(file)
        tensors = load_file(path)

        metadata: dict = {}
        try:
            from safetensors import safe_open

            with safe_open(path, framework="pt") as handle:
                raw = (handle.metadata() or {}).get("weetodd_h3")
            if raw:
                metadata = json.loads(raw)
        except (OSError, ValueError, json.JSONDecodeError):
            metadata = {}

        if "embeddings" not in tensors:
            raise ValueError(
                f"{os.path.basename(path)} has no 'embeddings' tensor — it does "
                "not look like a WeeTodd-Network conditioning payload."
            )

        embeddings = tensors["embeddings"]
        token_tags = tensors.get(
            "token_tags", torch.zeros(embeddings.shape[0], dtype=torch.long)
        )
        if cast_to != "keep":
            dtype = getattr(torch, cast_to)
            embeddings = embeddings.to(dtype)

        # Batch for ComfyUI conventions: (tokens, dim) -> (1, tokens, dim).
        batched = embeddings.unsqueeze(0) if embeddings.dim() == 2 else embeddings
        extras = {
            "weetodd_h3": True,
            "prompt": metadata.get("prompt", ""),
            "task": metadata.get("task", "t2va"),
            "token_count": metadata.get("token_count", int(embeddings.shape[0])),
            "weetodd_token_tags": token_tags,
        }
        for optional in ("condition_video_rows", "condition_audio_rows"):
            if optional in tensors:
                extras[optional] = tensors[optional]
        conditioning = [[batched, extras]]

        return (
            conditioning,
            batched,
            token_tags,
            metadata.get("prompt", ""),
            json.dumps(metadata or {"warning": "payload had no metadata"}, indent=2),
        )


NODE_CLASS_MAPPINGS = {
    "WeeToddH3ConditioningReceive": WeeToddH3ConditioningReceive,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WeeToddH3ConditioningReceive": "WeeTodd H3 Conditioning Receiver",
}
