"""WeeTodd-Network — ship WeeTodd H3 conditioning tensors to a remote ComfyUI.

This pack runs on the machine that hosts WeeTodd-Nodes (the MLX/Apple-silicon
side). It serializes the ``WEETODD_H3_CONDITIONING`` produced by
"WeeTodd H3 Text Encode (Qwen3-VL)" into a safetensors payload and uploads it
over the network to another ComfyUI instance's input folder using ComfyUI's
built-in ``/upload/image`` HTTP endpoint. A standalone companion node
(``weetodd_h3_conditioning_receiver.py``, torch-only, no WeeTodd or MLX
dependency) loads the payload on the remote instance.

The remote ComfyUI must be started with ``--listen`` (or ``--listen 0.0.0.0``)
so it accepts connections from other computers on the LAN.
"""

from .latents import (
    NODE_CLASS_MAPPINGS as _LATENT_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as _LATENT_NAMES,
)
from .sender import (
    NODE_CLASS_MAPPINGS as _SENDER_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as _SENDER_NAMES,
)

NODE_CLASS_MAPPINGS = {**_SENDER_NODES, **_LATENT_NODES}
NODE_DISPLAY_NAME_MAPPINGS = {**_SENDER_NAMES, **_LATENT_NAMES}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
