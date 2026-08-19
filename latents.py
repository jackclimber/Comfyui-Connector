"""Receive DiT output latents from another machine and rebuild WEETODD_H3_LATENTS."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

_EXTENSION = ".safetensors"


def _ensure_wee_todd_importable() -> None:
    """WeeTodd-Network sorts before WeeTodd-Nodes, so add its src path ourselves."""
    sibling = Path(__file__).resolve().parent.parent / "WeeTodd-Nodes" / "src"
    if sibling.is_dir() and str(sibling) not in sys.path:
        sys.path.insert(0, str(sibling))


def _input_directory() -> str:
    import folder_paths

    return folder_paths.get_input_directory()


def _list_payload_files() -> list[str]:
    root = _input_directory()
    found: list[str] = []
    for current, _dirs, files in os.walk(root):
        for name in files:
            if name.lower().endswith(_EXTENSION):
                relative = os.path.relpath(os.path.join(current, name), root)
                found.append(relative.replace(os.sep, "/"))
    return sorted(found) or ["(no .safetensors files in input folder yet)"]


def _resolve(file: str) -> str:
    root = os.path.abspath(_input_directory())
    path = os.path.abspath(os.path.join(root, file))
    if os.path.commonpath([root, path]) != root:
        raise ValueError("Latent payload path escapes the input directory.")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No latent payload at {path}. Upload the DiT output first "
            "(the Streamlit orchestrator does this automatically)."
        )
    return path


def _load_payload(path: str):
    import mlx.core as mx

    metadata: dict = {}
    try:
        tensors, raw_metadata = mx.load(path, return_metadata=True)
        raw = (raw_metadata or {}).get("weetodd_h3_latents")
        if raw:
            metadata = json.loads(raw)
    except TypeError:
        tensors = mx.load(path)
    return tensors, metadata


class WeeToddH3LatentsReceive:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file": (
                    _list_payload_files(),
                    {
                        "tooltip": (
                            "A latent payload written by the WeeTodd H3 Latent "
                            "Saver on the DiT machine and uploaded into this "
                            "instance's input folder."
                        )
                    },
                ),
                "components": ("WEETODD_H3_COMPONENTS",),
                "config": ("WEETODD_H3_CONFIG",),
            },
            "optional": {
                "num_frames_override": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 4096,
                        "tooltip": (
                            "0 uses the payload metadata (or derives 24 fps frames "
                            "from the config duration when metadata is absent)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("WEETODD_H3_LATENTS", "STRING")
    RETURN_NAMES = ("latents", "latents_info")
    FUNCTION = "load"
    CATEGORY = "WeeTodd/network"
    DESCRIPTION = (
        "Rebuild synchronized WEETODD_H3_LATENTS from a safetensors payload "
        "produced on another machine, so the local H3 video and audio VAE "
        "decode nodes accept it. Latents must be in the sampler's normalized "
        "latent space."
    )

    @classmethod
    def IS_CHANGED(cls, file, **_kwargs):
        try:
            path = _resolve(file)
        except (FileNotFoundError, ValueError):
            return float("nan")
        stat = os.stat(path)
        return hashlib.sha256(f"{stat.st_mtime_ns}:{stat.st_size}".encode()).hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, file, **_kwargs):
        if isinstance(file, str) and file.startswith("(no .safetensors"):
            return "Upload a latent payload first, then refresh (R)."
        try:
            _resolve(file)
        except (FileNotFoundError, ValueError) as error:
            return str(error)
        return True

    def load(self, file, components, config, num_frames_override=0):
        _ensure_wee_todd_importable()
        import mlx.core as mx

        from wee_todd_nodes.sampling import H3Latents, H3TransformerSpec

        config.validate()
        path = _resolve(file)
        tensors, metadata = _load_payload(path)

        if "video" not in tensors:
            raise ValueError(
                f"{os.path.basename(path)} has no 'video' tensor — it does not "
                "look like a WeeTodd H3 latent payload."
            )
        video = tensors["video"].astype(mx.float32)
        if video.ndim == 4:
            video = video[None]  # tolerate an unbatched (C, T, H, W) layout
        if video.ndim != 5:
            raise ValueError(
                f"H3 video latents must have shape (1, C, T, H, W); got {video.shape}."
            )
        audio = tensors.get("audio")
        if audio is not None:
            audio = audio.astype(mx.float32)
            if audio.ndim == 2:
                audio = audio[None]
            if audio.ndim != 3:
                raise ValueError(
                    f"H3 audio latents must have shape (1, C, T); got {audio.shape}."
                )
        mx.eval(video) if audio is None else mx.eval(video, audio)

        if num_frames_override:
            num_frames = int(num_frames_override)
        elif "num_frames" in metadata:
            num_frames = int(metadata["num_frames"])
        else:
            requested = round(config.duration_seconds * 24)
            try:
                from minimax_h3_mlx.packing import align_num_frames

                num_frames = align_num_frames(requested)
            except ImportError:
                # H3 windows hold 17k + 5 frames (5, 22, ..., 124 for 5 s at 24 fps).
                num_frames = 17 * max(0, -(-(requested - 5) // 17)) + 5
        fps = int(metadata.get("fps", 24))
        sample_rate = int(metadata.get("sample_rate", 32000))

        latents = H3Latents(
            video=video,
            audio=audio,
            num_frames=num_frames,
            width=int(metadata.get("width", config.width)),
            height=int(metadata.get("height", config.height)),
            fps=fps,
            sample_rate=sample_rate,
            transformer_evaluations=int(metadata.get("transformer_evaluations", 0)),
            seconds_per_evaluation=float(metadata.get("seconds_per_evaluation", 0.0)),
            total_seconds=float(metadata.get("total_seconds", 0.0)),
            transformer_spec=H3TransformerSpec.from_components(components),
            generation_config=config,
        )
        info = {
            "file": file,
            "video_shape": list(video.shape),
            "audio_shape": None if audio is None else list(audio.shape),
            "audio_present": audio is not None,
            "num_frames": num_frames,
            "fps": fps,
            "sample_rate": sample_rate,
            "payload_metadata": metadata or None,
            "note": (
                "Latents are assumed to be in the sampler's normalized latent "
                "space; the decode nodes apply the VAE mean/std."
            ),
        }
        return latents, json.dumps(info, indent=2, sort_keys=True)


NODE_CLASS_MAPPINGS = {
    "WeeToddH3LatentsReceive": WeeToddH3LatentsReceive,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WeeToddH3LatentsReceive": "WeeTodd H3 Latents Receiver",
}
