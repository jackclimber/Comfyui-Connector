"""Sender node: WEETODD_H3_CONDITIONING → remote ComfyUI over HTTP."""

from __future__ import annotations

import io
import json
import socket
import time
import urllib.error
import urllib.request
import uuid

import numpy as np

_PAYLOAD_VERSION = 1
_FLOAT_DTYPES = ("float16", "float32")


def _to_numpy(value, float_dtype: str = "float16") -> np.ndarray | None:
    """Convert an MLX / torch / array-like tensor to a contiguous numpy array.

    Floating point data is cast to ``float_dtype`` (bfloat16 has no numpy
    equivalent, so it is materialized through float32 first). Integer and bool
    data keeps its dtype.
    """
    if value is None:
        return None
    module = type(value).__module__
    if module.startswith("mlx"):
        import mlx.core as mx

        if value.dtype in (mx.bfloat16, mx.float16, mx.float32, mx.float64):
            value = value.astype(mx.float32)
        array = np.array(value)
    elif module.startswith("torch"):
        tensor = value.detach().cpu()
        if tensor.dtype.is_floating_point:
            tensor = tensor.float()
        array = tensor.numpy()
    else:
        array = np.asarray(value)
    if np.issubdtype(array.dtype, np.floating):
        array = array.astype(float_dtype)
    return np.ascontiguousarray(array)


def _save_safetensors(tensors: dict[str, np.ndarray], metadata: dict[str, str]) -> bytes:
    try:
        from safetensors.numpy import save
    except ImportError as error:  # pragma: no cover - environment guard
        raise RuntimeError(
            "WeeTodd-Network requires the 'safetensors' package "
            "(pip install safetensors)."
        ) from error
    return save(tensors, metadata=metadata)


def _multipart_body(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    boundary: str,
) -> bytes:
    body = io.BytesIO()
    for name, value in fields.items():
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.write(str(value).encode())
        body.write(b"\r\n")
    body.write(f"--{boundary}\r\n".encode())
    body.write(
        f'Content-Disposition: form-data; name="{file_field}"; '
        f'filename="{filename}"\r\n'.encode()
    )
    body.write(b"Content-Type: application/octet-stream\r\n\r\n")
    body.write(file_bytes)
    body.write(f"\r\n--{boundary}--\r\n".encode())
    return body.getvalue()


def upload_to_comfyui(
    host: str,
    port: int,
    filename: str,
    file_bytes: bytes,
    *,
    subfolder: str = "",
    overwrite: bool = True,
    timeout: float = 60.0,
) -> dict:
    """POST a file into a remote ComfyUI instance's input folder."""
    boundary = f"----WeeToddNetwork{uuid.uuid4().hex}"
    fields = {
        "type": "input",
        "subfolder": subfolder,
        "overwrite": "true" if overwrite else "false",
    }
    body = _multipart_body(fields, "image", filename, file_bytes, boundary)
    url = f"http://{host}:{port}/upload/image"
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8", errors="replace")
            status = response.status
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(
            f"Remote ComfyUI at {host}:{port} rejected the upload "
            f"(HTTP {error.code}): {detail}"
        ) from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Could not reach ComfyUI at {host}:{port}: {error.reason}. "
            "Check that the remote instance is running, was started with "
            "--listen, and that the port is open on its firewall."
        ) from error
    except socket.timeout as error:
        raise RuntimeError(
            f"Upload to {host}:{port} timed out after {timeout:.0f}s."
        ) from error
    if status != 200:
        raise RuntimeError(f"Remote ComfyUI upload returned HTTP {status}: {payload[:500]}")
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return {"raw_response": payload[:500]}


def serialize_h3_conditioning(
    conditioning,
    float_dtype: str = "float16",
) -> tuple[bytes, dict]:
    """Pack an H3Conditioning dataclass into safetensors bytes plus a summary."""
    if float_dtype not in _FLOAT_DTYPES:
        raise ValueError(f"float_dtype must be one of {_FLOAT_DTYPES}.")
    embeddings = _to_numpy(getattr(conditioning, "embeddings", None), float_dtype)
    token_tags = _to_numpy(getattr(conditioning, "token_tags", None), float_dtype)
    if embeddings is None:
        raise ValueError(
            "This conditioning has no embeddings tensor. Connect the output of a "
            "WeeTodd H3 encode node."
        )
    tensors: dict[str, np.ndarray] = {"embeddings": embeddings}
    if token_tags is not None:
        tensors["token_tags"] = token_tags
    for optional_name in ("condition_video_rows", "condition_audio_rows"):
        optional = _to_numpy(getattr(conditioning, optional_name, None), float_dtype)
        if optional is not None:
            tensors[optional_name] = optional

    summary = {
        "payload_version": _PAYLOAD_VERSION,
        "source": "WeeTodd-Network",
        "source_host": socket.gethostname(),
        "created_unix": time.time(),
        "prompt": getattr(conditioning, "prompt", ""),
        "task": getattr(conditioning, "task", "t2va"),
        "token_count": int(getattr(conditioning, "token_count", embeddings.shape[0])),
        "load_vision": bool(getattr(conditioning, "load_vision", False)),
        "visual_condition_strength": float(
            getattr(conditioning, "visual_condition_strength", 0.999)
        ),
        "audio_condition_strength": float(
            getattr(conditioning, "audio_condition_strength", 1.0)
        ),
        "keyframe_anchors": list(getattr(conditioning, "keyframe_anchors", ()) or ()),
        "float_dtype": float_dtype,
        "tensors": {
            name: {"shape": list(array.shape), "dtype": str(array.dtype)}
            for name, array in tensors.items()
        },
        "encoder": "Qwen3-VL (MiniMax H3, WeeTodd-Nodes)",
    }
    metadata = {"weetodd_h3": json.dumps(summary, sort_keys=True)}
    return _save_safetensors(tensors, metadata), summary


class WeeToddH3ConditioningNetSend:
    """Serialize H3 conditioning and push it to another ComfyUI on the network."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("WEETODD_H3_CONDITIONING",),
                "host": (
                    "STRING",
                    {
                        "default": "192.168.1.100",
                        "tooltip": "IP address or hostname of the remote ComfyUI machine.",
                    },
                ),
                "port": (
                    "INT",
                    {"default": 8188, "min": 1, "max": 65535},
                ),
                "filename": (
                    "STRING",
                    {
                        "default": "weetodd_h3_conditioning",
                        "tooltip": (
                            "Name of the .safetensors file created in the remote "
                            "instance's input folder."
                        ),
                    },
                ),
                "subfolder": (
                    "STRING",
                    {
                        "default": "weetodd",
                        "tooltip": "Subfolder inside the remote input directory.",
                    },
                ),
                "float_dtype": (
                    list(_FLOAT_DTYPES),
                    {
                        "default": "float16",
                        "tooltip": (
                            "Transfer precision for floating-point tensors. float16 "
                            "halves the payload; float32 is lossless for bf16 sources."
                        ),
                    },
                ),
                "overwrite": ("BOOLEAN", {"default": True}),
                "timeout_seconds": (
                    "FLOAT",
                    {"default": 60.0, "min": 1.0, "max": 3600.0, "step": 1.0},
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("transfer_info",)
    FUNCTION = "send"
    OUTPUT_NODE = True
    CATEGORY = "WeeTodd/network"
    DESCRIPTION = (
        "Serialize WeeTodd H3 conditioning (Qwen3-VL embeddings + token tags) to "
        "safetensors and upload it to a remote ComfyUI's input folder via its "
        "/upload HTTP API. Load it there with the WeeTodd H3 Conditioning "
        "Receiver node."
    )

    def send(
        self,
        conditioning,
        host,
        port,
        filename,
        subfolder,
        float_dtype,
        overwrite,
        timeout_seconds,
    ):
        host = str(host).strip()
        if not host:
            raise ValueError("Remote host must not be empty.")
        safe_name = str(filename).strip() or "weetodd_h3_conditioning"
        for separator in ("/", "\\", ".."):
            if separator in safe_name:
                raise ValueError("Filename must not contain path separators.")
        if not safe_name.endswith(".safetensors"):
            safe_name += ".safetensors"
        safe_subfolder = str(subfolder).strip().strip("/\\")
        if ".." in safe_subfolder:
            raise ValueError("Subfolder must not contain '..'.")

        started = time.perf_counter()
        payload, summary = serialize_h3_conditioning(conditioning, float_dtype)
        serialize_seconds = time.perf_counter() - started

        started = time.perf_counter()
        response = upload_to_comfyui(
            host,
            int(port),
            safe_name,
            payload,
            subfolder=safe_subfolder,
            overwrite=bool(overwrite),
            timeout=float(timeout_seconds),
        )
        upload_seconds = time.perf_counter() - started

        info = {
            "status": "uploaded",
            "remote": f"{host}:{int(port)}",
            "remote_file": (
                f"{safe_subfolder}/{safe_name}" if safe_subfolder else safe_name
            ),
            "payload_bytes": len(payload),
            "payload_megabytes": round(len(payload) / (1024 * 1024), 3),
            "serialize_seconds": round(serialize_seconds, 3),
            "upload_seconds": round(upload_seconds, 3),
            "server_response": response,
            **summary,
        }
        return (json.dumps(info, indent=2, sort_keys=True),)


class WeeToddH3ConditioningSaveLocal:
    """Save the same payload to a local path instead of uploading (e.g. rsync/NFS)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("WEETODD_H3_CONDITIONING",),
                "path": (
                    "STRING",
                    {
                        "default": "output/weetodd_h3_conditioning.safetensors",
                        "tooltip": (
                            "Local file path. Point it at a shared/synced folder to "
                            "move conditioning between machines without HTTP."
                        ),
                    },
                ),
                "float_dtype": (list(_FLOAT_DTYPES), {"default": "float16"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("save_info",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "WeeTodd/network"
    DESCRIPTION = (
        "Serialize WeeTodd H3 conditioning to a local .safetensors file, for "
        "transfer over a shared folder instead of the ComfyUI HTTP API."
    )

    def save(self, conditioning, path, float_dtype):
        from pathlib import Path

        target = Path(str(path).strip()).expanduser()
        if not str(target).endswith(".safetensors"):
            target = target.with_suffix(".safetensors")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload, summary = serialize_h3_conditioning(conditioning, float_dtype)
        partial = target.with_name(f".{target.name}.partial")
        partial.write_bytes(payload)
        partial.replace(target)
        info = {
            "status": "saved",
            "path": str(target),
            "payload_bytes": len(payload),
            **summary,
        }
        return (json.dumps(info, indent=2, sort_keys=True),)


NODE_CLASS_MAPPINGS = {
    "WeeToddH3ConditioningNetSend": WeeToddH3ConditioningNetSend,
    "WeeToddH3ConditioningSaveLocal": WeeToddH3ConditioningSaveLocal,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WeeToddH3ConditioningNetSend": "WeeTodd H3 Conditioning → Remote ComfyUI",
    "WeeToddH3ConditioningSaveLocal": "WeeTodd H3 Conditioning → File",
}
