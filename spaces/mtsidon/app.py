#!/usr/bin/env python3
"""MT-Sidon demo: restore every speaker of a degraded recording, or one target speaker.

The model is an MT-Sidon release (model.safetensors and config.json, as scripts/mtsidon/export.sh writes it):
MTSIDON_MODEL names a local release directory or a Hugging Face Hub repository. The diarizer's weights are downloaded
from nvidia/Nemotron-3-Diarization unless MTSIDON_DIARIZER names the .nemo file. The `sidon` package is imported from
the environment, or from a copy of this repository's src/ directory next to this file.

  MTSIDON_MODEL=./release python spaces/mtsidon/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE / "src", HERE.parent.parent / "src"):
    if (candidate / "sidon" / "mtsidon").is_dir():
        sys.path.insert(0, str(candidate))
        break

try:
    import spaces
    HAS_SPACES = True
except ImportError:
    HAS_SPACES = False

import gradio as gr
import numpy as np
import torch

from sidon.dialoguesidon2.infer import prepare
from sidon.mtsidon.infer import MAX_SECONDS, SR, SpeakerVerifier, extract_target, separate
from sidon.mtsidon.release import load_release

MAX_TRACKS = 8  # the diarizer's channels: the most speakers a recording can give or a user can ask for
_state: dict = {}


def model_directory() -> Path:
    source = os.environ.get("MTSIDON_MODEL")
    if not source:
        raise RuntimeError("Set MTSIDON_MODEL to an MT-Sidon release directory or a Hugging Face Hub repository")
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, allow_patterns=["model.safetensors", "config.json"],
                                  token=os.environ.get("HF_TOKEN")))


def get_model():
    """The model, loaded once on the CPU and moved to the GPU when there is one."""
    if "model" not in _state:
        _state["model"] = load_release(model_directory(), "cpu", os.environ.get("MTSIDON_DIARIZER"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _state["model"].device != device:
        _state["model"].to(device)
    return _state["model"]


def get_verifier(device) -> SpeakerVerifier:
    if "verifier" not in _state or _state["verifier_device"] != str(device):
        _state["verifier"], _state["verifier_device"] = SpeakerVerifier(device), str(device)
    return _state["verifier"]


def to_tensor(audio: tuple[int, np.ndarray]) -> tuple[torch.Tensor, int]:
    """Gradio audio (rate, [N] or [N, C] samples) -> ([C, N] float waveform, rate)."""
    rate, samples = audio
    wave = torch.from_numpy(samples.copy()).float()
    if np.issubdtype(samples.dtype, np.integer):
        wave = wave / float(np.iinfo(samples.dtype).max)
    return (wave.T if wave.ndim == 2 else wave[None]), rate


def to_output(track: torch.Tensor) -> tuple[int, np.ndarray]:
    return SR, (track.clamp(-1, 1).cpu().numpy() * 32767).astype(np.int16)


def restore_speakers(audio, speakers: str):
    """Every speaker of the recording: MAX_TRACKS audio updates and a status line."""
    if audio is None:
        raise gr.Error("Please upload a recording.")
    wave, rate = to_tensor(audio)
    if wave.numel() == 0:
        raise gr.Error("The recording is empty.")
    count = None if speakers == "auto" else int(speakers)
    seconds = wave.size(-1) / rate
    if count and seconds > MAX_SECONDS:
        raise gr.Error(f"A known speaker count is for recordings of at most {MAX_SECONDS:g} s; choose auto.")
    tracks = separate(get_model(), wave, rate, count)
    shown = tracks[:MAX_TRACKS]
    updates = [gr.update(value=to_output(track), visible=True) for track in shown]
    updates += [gr.update(value=None, visible=False)] * (MAX_TRACKS - len(shown))
    status = f"{len(tracks)} speaker(s) restored from {seconds:.1f} s of audio."
    if len(tracks) > len(shown):
        status += f" The first {len(shown)} are shown."
    return (*updates, status)


def restore_target(mixture, enrollment):
    """The speaker of the enrollment utterance: one track and a status line."""
    if mixture is None or enrollment is None:
        raise gr.Error("Please upload a recording and an enrollment utterance of the target speaker.")
    wave, rate = to_tensor(mixture)
    reference, reference_rate = to_tensor(enrollment)
    if wave.numel() == 0 or reference.numel() == 0:
        raise gr.Error("The recording or the enrollment utterance is empty.")
    wave = prepare(wave, rate)[0]
    if wave.numel() > MAX_SECONDS * SR:
        raise gr.Error(f"Target extraction is for recordings of at most {MAX_SECONDS:g} s.")
    model = get_model()
    track, record = extract_target(model, wave, reference.mean(0), reference_rate, get_verifier(model.device))
    how = ("the diarizer's channel of the enrollment speaker" if record["mode"] == "anchor"
           else "the restored speaker closest to the enrollment (speaker verification)")
    return to_output(track), f"Target taken from {how}."


if HAS_SPACES:
    get_model()  # loaded at startup, so that a GPU call only moves the model and runs it
    restore_speakers = spaces.GPU(duration=120)(restore_speakers)
    restore_target = spaces.GPU(duration=120)(restore_target)


with gr.Blocks(title="MT-Sidon: multi-speaker speech restoration") as demo:
    gr.Markdown(
        """
        # MT-Sidon: speech restoration for one to four speakers
        Upload a degraded monaural recording. A frozen speaker diarizer finds who speaks when, and MT-Sidon
        **extracts and restores** each speaker as a clean 24 kHz track, one forward pass per speaker, without
        sampling: the same input always gives the same output.
        Recordings of up to 120 s are processed in one pass. Longer ones are diarized as a whole and restored in
        30 s windows.
        """
    )
    with gr.Tab("All speakers"):
        with gr.Row():
            with gr.Column():
                all_input = gr.Audio(label="Recording", type="numpy")
                all_count = gr.Radio(["auto", *map(str, range(1, MAX_TRACKS + 1))], value="auto",
                                     label="Number of speakers",
                                     info="auto: the speakers the diarizer detects (at most four per 30 s "
                                          "window). A number: that many of the diarizer's most active "
                                          "channels (recordings of at most 120 s). Choose the true count: "
                                          "a channel without speech still gives a track. The model was "
                                          "trained on mixtures of up to four speakers.")
                all_button = gr.Button("Restore", variant="primary")
            with gr.Column():
                all_status = gr.Textbox(label="Result", interactive=False)
                all_outputs = [gr.Audio(label=f"Speaker {k + 1}", visible=k == 0) for k in range(MAX_TRACKS)]
        all_button.click(restore_speakers, [all_input, all_count], [*all_outputs, all_status])
    with gr.Tab("Target speaker"):
        with gr.Row():
            with gr.Column():
                target_input = gr.Audio(label="Recording (at most 120 s)", type="numpy")
                target_enrollment = gr.Audio(label="Enrollment utterance of the target speaker", type="numpy")
                target_button = gr.Button("Extract", variant="primary")
            with gr.Column():
                target_status = gr.Textbox(label="Result", interactive=False)
                target_output = gr.Audio(label="Target speaker")
        target_button.click(restore_target, [target_input, target_enrollment], [target_output, target_status])

if __name__ == "__main__":
    demo.launch()
