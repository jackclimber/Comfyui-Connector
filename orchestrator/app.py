"""Streamlit orchestrator for the split WeeTodd H3 pipeline.

Run with:  streamlit run app.py

Stage 1 (Mac):     Qwen3-VL text encode  -> conditioning payload
Stage 2 (DiT box): conditioning payload  -> DiT sampling -> latent payload
Stage 3 (Mac):     latent payload        -> VAE decode -> published MP4

Export each of the three workflows from ComfyUI with "Save (API format)" and
point the sidebar at them. The app injects the prompt, run-scoped filenames,
and keep-warm flags; everything else in your workflows is preserved.
"""

from __future__ import annotations

import json
import time
import uuid

import streamlit as st

from comfy_api import (
    ComfyError,
    ComfyHost,
    check_reachable,
    stage_decode,
    stage_dit,
    stage_encode,
)

st.set_page_config(page_title="WeeTodd H3 split pipeline", page_icon="🎬", layout="wide")
st.title("WeeTodd H3 split pipeline")
st.caption(
    "Text encode + VAE decode on this Mac (MLX, warm) — DiT sampling on the "
    "remote CUDA box."
)

with st.sidebar:
    st.header("Machines")
    mac_host = st.text_input("Mac ComfyUI host", "127.0.0.1")
    mac_port = st.number_input("Mac ComfyUI port", 1, 65535, 8188)
    remote_host = st.text_input("DiT ComfyUI host", "192.168.1.100")
    remote_port = st.number_input("DiT ComfyUI port", 1, 65535, 8188)

    st.header("Workflows (API format)")
    encode_file = st.file_uploader("1 — Encode (Mac)", type="json", key="wf_encode")
    dit_file = st.file_uploader("2 — DiT (remote)", type="json", key="wf_dit")
    decode_file = st.file_uploader("3 — Decode (Mac)", type="json", key="wf_decode")

    st.header("Options")
    keep_warm = st.checkbox(
        "Keep Qwen3-VL encoder warm between runs",
        value=True,
        help="Sets unload_after_encode=False on the encode node.",
    )
    st.caption(
        "Keep the VAEs warm by setting unload_after_decode=False on the decode "
        "nodes inside workflow 3 before exporting it."
    )

mac = ComfyHost(mac_host, int(mac_port), "Mac ComfyUI")
remote = ComfyHost(remote_host, int(remote_port), "DiT ComfyUI")

prompt_text = st.text_area(
    "Prompt",
    height=120,
    placeholder="A scarlet macaw gliding through mist at dawn, wingbeats audible...",
)

col_run, col_check = st.columns([1, 1])
with col_check:
    if st.button("Check both machines"):
        for target in (mac, remote):
            try:
                stats = check_reachable(target)
                system = stats.get("system", {})
                st.success(
                    f"{target.label} @ {target.base} — ComfyUI "
                    f"{system.get('comfyui_version', '?')}"
                )
            except ComfyError as error:
                st.error(str(error))

run_clicked = col_run.button("Generate", type="primary", use_container_width=True)

if run_clicked:
    if not prompt_text.strip():
        st.error("Enter a prompt first.")
        st.stop()
    missing = [
        label
        for label, file in (
            ("encode", encode_file),
            ("DiT", dit_file),
            ("decode", decode_file),
        )
        if file is None
    ]
    if missing:
        st.error(f"Upload the {', '.join(missing)} workflow JSON(s) in the sidebar.")
        st.stop()

    workflows = {}
    for label, file in (("encode", encode_file), ("dit", dit_file), ("decode", decode_file)):
        file.seek(0)
        try:
            document = json.load(file)
        except json.JSONDecodeError as error:
            st.error(f"The {label} workflow is not valid JSON: {error}")
            st.stop()
        # Accept a full UI export by mistake and give a clear message.
        if "nodes" in document and "class_type" not in str(document.get("nodes", ""))[:200]:
            st.error(
                f"The {label} workflow looks like a UI export. Use "
                "'Save (API format)' in ComfyUI (enable dev mode options)."
            )
            st.stop()
        workflows[label] = document

    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    st.info(f"Run `{run_id}` started.")
    timings = {}

    try:
        with st.status("Stage 1/3 — text encode on the Mac...", expanded=True) as status:
            started = time.monotonic()
            conditioning, encode_info = stage_encode(
                mac, workflows["encode"], prompt_text, run_id, keep_encoder_warm=keep_warm
            )
            timings["encode"] = time.monotonic() - started
            status.update(
                label=(
                    f"Stage 1 done in {timings['encode']:.1f}s — "
                    f"{len(conditioning) / 1e6:.1f} MB conditioning"
                ),
                state="complete",
            )

        with st.status("Stage 2/3 — DiT sampling on the remote box...", expanded=True) as status:
            started = time.monotonic()
            latents, dit_info = stage_dit(remote, workflows["dit"], conditioning, run_id)
            timings["dit"] = time.monotonic() - started
            status.update(
                label=(
                    f"Stage 2 done in {timings['dit']:.1f}s — "
                    f"{len(latents) / 1e6:.1f} MB latents"
                ),
                state="complete",
            )

        with st.status("Stage 3/3 — VAE decode + publish on the Mac...", expanded=True) as status:
            started = time.monotonic()
            video_bytes, decode_info = stage_decode(mac, workflows["decode"], latents, run_id)
            timings["decode"] = time.monotonic() - started
            status.update(
                label=f"Stage 3 done in {timings['decode']:.1f}s", state="complete"
            )
    except ComfyError as error:
        st.error(str(error))
        st.stop()

    total = sum(timings.values())
    st.success(
        f"Done in {total:.1f}s — encode {timings['encode']:.1f}s · "
        f"DiT {timings['dit']:.1f}s · decode {timings['decode']:.1f}s"
    )
    if video_bytes:
        st.video(video_bytes)
        st.download_button(
            "Download MP4",
            video_bytes,
            file_name=f"{run_id}.mp4",
            mime="video/mp4",
        )
    else:
        st.warning(
            "The decode workflow finished but registered no video output. "
            "Outputs found: "
            f"{json.dumps(decode_info['all_outputs'], indent=2)}"
        )
    with st.expander("Run details"):
        st.json(
            {
                "run_id": run_id,
                "timings_seconds": {k: round(v, 2) for k, v in timings.items()},
                "encode": {k: v for k, v in encode_info.items() if k != "history"},
                "dit": {k: v for k, v in dit_info.items() if k != "history"},
                "decode": {k: v for k, v in decode_info.items() if k != "history"},
            }
        )
