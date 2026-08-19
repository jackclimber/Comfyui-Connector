"""WeeTodd-Network — ship WeeTodd H3 tensors between ComfyUI instances.

One repo, two roles, auto-detected at load time:

- **MLX machine** (Apple silicon running WeeTodd-Nodes): registers the sender
  nodes (Conditioning → Remote ComfyUI / → File) and the H3 Latents Receiver.
- **Non-MLX machine** (e.g. the CUDA DiT box): registers the torch-only
  receiver nodes — WeeTodd H3 Conditioning Receiver and WeeTodd H3 Latent
  Saver — loaded from ``receiver_for_remote/``.

So you can push this folder to git and pull it into ``custom_nodes/`` on both
computers; each side gets exactly the nodes it needs. The remote ComfyUI must
be started with ``--listen`` (e.g. ``--listen 0.0.0.0``) to accept LAN
connections.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PACK_DIR = Path(__file__).resolve().parent

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}


def _mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401

        return True
    except Exception:
        return False


def _load_remote_module(filename: str):
    path = _PACK_DIR / "receiver_for_remote" / filename
    spec = importlib.util.spec_from_file_location(
        f"weetodd_network_remote_{path.stem}", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if _mlx_available():
    # MLX side: sender nodes + latents receiver.
    from .latents import (
        NODE_CLASS_MAPPINGS as _LATENT_NODES,
        NODE_DISPLAY_NAME_MAPPINGS as _LATENT_NAMES,
    )
    from .sender import (
        NODE_CLASS_MAPPINGS as _SENDER_NODES,
        NODE_DISPLAY_NAME_MAPPINGS as _SENDER_NAMES,
    )

    NODE_CLASS_MAPPINGS.update({**_SENDER_NODES, **_LATENT_NODES})
    NODE_DISPLAY_NAME_MAPPINGS.update({**_SENDER_NAMES, **_LATENT_NAMES})
else:
    # Non-MLX side (DiT box): torch-only receiver nodes.
    for _filename in (
        "weetodd_h3_conditioning_receiver.py",
        "weetodd_h3_latent_saver.py",
    ):
        _module = _load_remote_module(_filename)
        NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
