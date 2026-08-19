"""Minimal ComfyUI HTTP API client + the three-stage WeeTodd pipeline stages.

Stage 1 (Mac / MLX):    text encode -> conditioning payload saved to output/
Stage 2 (DiT machine):  conditioning payload -> DiT sampling -> latent payload
Stage 3 (Mac / MLX):    latent payload -> VAE decode -> published MP4

All transport uses ComfyUI's own endpoints: POST /prompt, GET /history/{id},
GET /view, POST /upload/image. No extra services are required on either box.
"""

from __future__ import annotations

import copy
import json
import time
import uuid
from dataclasses import dataclass

import requests


class ComfyError(RuntimeError):
    pass


@dataclass(frozen=True)
class ComfyHost:
    host: str
    port: int
    label: str = "comfyui"

    @property
    def base(self) -> str:
        return f"http://{self.host}:{self.port}"


# --------------------------------------------------------------------------- #
# Raw API helpers
# --------------------------------------------------------------------------- #

def check_reachable(target: ComfyHost, timeout: float = 5.0) -> dict:
    try:
        response = requests.get(f"{target.base}/system_stats", timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        raise ComfyError(
            f"Cannot reach {target.label} at {target.base}: {error}. "
            "Is ComfyUI running (with --listen on remote machines)?"
        ) from error


def queue_prompt(target: ComfyHost, workflow: dict, client_id: str | None = None) -> str:
    payload = {"prompt": workflow, "client_id": client_id or uuid.uuid4().hex}
    response = requests.post(f"{target.base}/prompt", json=payload, timeout=30)
    if response.status_code != 200:
        raise ComfyError(
            f"{target.label} rejected the workflow (HTTP {response.status_code}): "
            f"{response.text[:1000]}"
        )
    body = response.json()
    if "prompt_id" not in body:
        raise ComfyError(f"{target.label} returned no prompt_id: {body}")
    return body["prompt_id"]


def wait_for_prompt(
    target: ComfyHost,
    prompt_id: str,
    *,
    timeout: float = 3600.0,
    poll_seconds: float = 1.0,
    progress_callback=None,
) -> dict:
    """Poll /history until the prompt completes; return its history entry."""
    started = time.monotonic()
    while True:
        elapsed = time.monotonic() - started
        if elapsed > timeout:
            raise ComfyError(
                f"{target.label} did not finish prompt {prompt_id} within "
                f"{timeout:.0f}s."
            )
        response = requests.get(f"{target.base}/history/{prompt_id}", timeout=30)
        response.raise_for_status()
        entry = response.json().get(prompt_id)
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                messages = [
                    item for item in status.get("messages", [])
                    if item and item[0] == "execution_error"
                ]
                detail = json.dumps(messages[-1][1], indent=2)[:2000] if messages else "unknown"
                raise ComfyError(f"{target.label} execution failed: {detail}")
            if status.get("completed", True):
                return entry
        if progress_callback is not None:
            progress_callback(elapsed)
        time.sleep(poll_seconds)


def upload_input(
    target: ComfyHost,
    filename: str,
    data: bytes,
    *,
    subfolder: str = "weetodd",
    overwrite: bool = True,
) -> dict:
    response = requests.post(
        f"{target.base}/upload/image",
        files={"image": (filename, data, "application/octet-stream")},
        data={
            "type": "input",
            "subfolder": subfolder,
            "overwrite": "true" if overwrite else "false",
        },
        timeout=300,
    )
    if response.status_code != 200:
        raise ComfyError(
            f"Upload to {target.label} failed (HTTP {response.status_code}): "
            f"{response.text[:500]}"
        )
    return response.json()


def download_view(
    target: ComfyHost,
    filename: str,
    *,
    subfolder: str = "",
    folder_type: str = "output",
) -> bytes:
    response = requests.get(
        f"{target.base}/view",
        params={"filename": filename, "subfolder": subfolder, "type": folder_type},
        timeout=600,
    )
    if response.status_code != 200:
        raise ComfyError(
            f"Download from {target.label} failed for {subfolder}/{filename} "
            f"(HTTP {response.status_code})."
        )
    return response.content


def collect_output_files(history_entry: dict) -> list[dict]:
    """Every {filename, subfolder, type} dict any node registered in its ui outputs."""
    found = []
    for node_output in (history_entry.get("outputs") or {}).values():
        for value in node_output.values():
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict) and "filename" in item:
                        found.append(item)
    return found


# --------------------------------------------------------------------------- #
# Workflow (API format) editing
# --------------------------------------------------------------------------- #

def find_nodes(workflow: dict, class_type: str) -> list[str]:
    return [
        node_id
        for node_id, node in workflow.items()
        if isinstance(node, dict) and node.get("class_type") == class_type
    ]


def require_node(workflow: dict, class_type: str, stage: str) -> str:
    nodes = find_nodes(workflow, class_type)
    if not nodes:
        raise ComfyError(
            f"The {stage} workflow has no '{class_type}' node. Add it in ComfyUI "
            "and re-export with 'Save (API format)'."
        )
    return nodes[0]


def set_input(workflow: dict, node_id: str, name: str, value) -> None:
    workflow[node_id].setdefault("inputs", {})[name] = value


# --------------------------------------------------------------------------- #
# Pipeline stages
# --------------------------------------------------------------------------- #

def stage_encode(
    mac: ComfyHost,
    workflow_template: dict,
    prompt_text: str,
    run_id: str,
    *,
    keep_encoder_warm: bool = True,
    timeout: float = 1800.0,
    progress_callback=None,
) -> tuple[bytes, dict]:
    """Run the text-encode workflow on the Mac and return the conditioning payload."""
    workflow = copy.deepcopy(workflow_template)
    encode_id = require_node(workflow, "WeeToddH3TextEncode", "encode")
    set_input(workflow, encode_id, "prompt", prompt_text)
    set_input(workflow, encode_id, "unload_after_encode", not keep_encoder_warm)

    filename = f"{run_id}_cond.safetensors"
    save_id = require_node(workflow, "WeeToddH3ConditioningSaveLocal", "encode")
    set_input(workflow, save_id, "path", f"output/streamlit/{filename}")

    prompt_id = queue_prompt(mac, workflow)
    entry = wait_for_prompt(
        mac, prompt_id, timeout=timeout, progress_callback=progress_callback
    )
    payload = download_view(mac, filename, subfolder="streamlit", folder_type="output")
    return payload, {"prompt_id": prompt_id, "bytes": len(payload), "history": entry}


def stage_dit(
    remote: ComfyHost,
    workflow_template: dict,
    conditioning_payload: bytes,
    run_id: str,
    *,
    timeout: float = 3600.0,
    progress_callback=None,
) -> tuple[bytes, dict]:
    """Ship conditioning to the DiT machine, sample, and return the latent payload."""
    cond_name = f"{run_id}_cond.safetensors"
    upload_input(remote, cond_name, conditioning_payload, subfolder="weetodd")

    workflow = copy.deepcopy(workflow_template)
    receive_id = require_node(workflow, "WeeToddH3ConditioningReceive", "DiT")
    set_input(workflow, receive_id, "file", f"weetodd/{cond_name}")
    save_id = require_node(workflow, "WeeToddH3LatentSave", "DiT")
    set_input(workflow, save_id, "filename_prefix", f"{run_id}_latents")

    prompt_id = queue_prompt(remote, workflow)
    entry = wait_for_prompt(
        remote, prompt_id, timeout=timeout, progress_callback=progress_callback
    )
    latent_files = [
        item
        for item in collect_output_files(entry)
        if item["filename"].endswith(".safetensors")
    ]
    if not latent_files:
        raise ComfyError(
            "The DiT workflow finished but registered no latent payload. Check "
            "that WeeTodd H3 Latent Saver is connected to the sampler output."
        )
    chosen = latent_files[0]
    payload = download_view(
        remote,
        chosen["filename"],
        subfolder=chosen.get("subfolder", ""),
        folder_type=chosen.get("type", "output"),
    )
    return payload, {
        "prompt_id": prompt_id,
        "bytes": len(payload),
        "file": chosen,
        "history": entry,
    }


def stage_decode(
    mac: ComfyHost,
    workflow_template: dict,
    latent_payload: bytes,
    run_id: str,
    *,
    timeout: float = 3600.0,
    progress_callback=None,
) -> tuple[bytes | None, dict]:
    """Ship latents back to the Mac, VAE-decode, publish, and fetch the MP4."""
    latent_name = f"{run_id}_latents.safetensors"
    upload_input(mac, latent_name, latent_payload, subfolder="weetodd")

    workflow = copy.deepcopy(workflow_template)
    receive_id = require_node(workflow, "WeeToddH3LatentsReceive", "decode")
    set_input(workflow, receive_id, "file", f"weetodd/{latent_name}")
    for publish_id in find_nodes(workflow, "WeeToddH3PublishVideoAudio"):
        set_input(workflow, publish_id, "filename_prefix", f"streamlit/{run_id}")

    prompt_id = queue_prompt(mac, workflow)
    entry = wait_for_prompt(
        mac, prompt_id, timeout=timeout, progress_callback=progress_callback
    )
    videos = [
        item
        for item in collect_output_files(entry)
        if item["filename"].lower().endswith((".mp4", ".webm", ".mov"))
    ]
    video_bytes = None
    chosen = None
    if videos:
        chosen = videos[0]
        video_bytes = download_view(
            mac,
            chosen["filename"],
            subfolder=chosen.get("subfolder", ""),
            folder_type=chosen.get("type", "output"),
        )
    return video_bytes, {
        "prompt_id": prompt_id,
        "file": chosen,
        "all_outputs": collect_output_files(entry),
        "history": entry,
    }
