"""Release checkpoints of MT-Sidon: a directory with model.safetensors (the conditioner, the speaker kernels, the
readout head and the frozen SSL-VAE with its statistics) and config.json (the model config, without local paths).

The diarizer's weights are NVIDIA's and are not part of a release: loading reads them from the .nemo file of
https://huggingface.co/nvidia/Nemotron-3-Diarization (given with --diarizer / `diarizer`, found in the release
directory, or downloaded from the hub), under that model card's licence.

  python -m sidon.mtsidon.release --checkpoint <training final.ckpt> --out <release dir>
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

FORMAT = "mtsidon"
VERSION = 1
DIARIZER_REPO = "nvidia/Nemotron-3-Diarization"
DIARIZER_FILE = "Nemotron-3-Diarization.nemo"
DIARIZER_PREFIX = "diarizer."


def release_config(cfg: dict, global_step: int | None = None) -> dict:
    """The model config without the local paths used only to build a fresh model."""
    cfg = deepcopy(cfg)
    cfg["vae_checkpoint"] = cfg["statistics_path"] = None
    cfg["diarizer"] = {**cfg.get("diarizer", {}), "checkpoint": None}
    return {"format": FORMAT, "version": VERSION, "global_step": global_step, "cfg": cfg}


def save_release(model, directory, global_step: int | None = None) -> Path:
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()
             if not key.startswith(DIARIZER_PREFIX)}
    save_file(state, str(directory / "model.safetensors"), metadata={"format": "pt"})
    (directory / "config.json").write_text(json.dumps(release_config(model.cfg, global_step), indent=1) + "\n")
    return directory


def diarizer_file(directory: Path | None = None, diarizer=None) -> Path:
    """The .nemo file: the given path, else the one in the release directory, else the hub's (cached)."""
    if diarizer is not None:
        return Path(diarizer)
    if directory is not None and (directory / DIARIZER_FILE).is_file():
        return directory / DIARIZER_FILE
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DIARIZER_REPO, DIARIZER_FILE))


def load_diarizer_weights(model, path) -> None:
    """Put the .nemo file's weights into the model's diarizer; the shape must be the one the model was built with."""
    import dataclasses

    from sidon.model.mtsidon.sortformer import load_sortformer

    sortformer = load_sortformer(path)
    if dataclasses.asdict(sortformer.cfg) != dataclasses.asdict(model.diarizer.sortformer.cfg):
        raise ValueError(f"{path} is not the diarizer this model was trained with")
    model.diarizer.sortformer.load_state_dict(sortformer.state_dict(), strict=True)


def load_release(directory, map_location: str | torch.device = "cpu", diarizer=None,
                 ssl_attention: str | None = None):
    """An MTSidon in eval mode from a release directory. Every key of the release must match exactly, and the only
    weights it lacks are the diarizer's, read from the .nemo file (diarizer_file). ssl_attention: the attention
    backend to run with (sidon.model.mtsidon.lightning_module.optimize_attention), when not the config's."""
    from safetensors.torch import load_file

    from sidon.model.mtsidon.lightning_module import MTSidon

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if config.get("format") != FORMAT or config.get("version") != VERSION:
        raise ValueError(f"{directory} is not an MT-Sidon release (format {config.get('format')!r})")
    if ssl_attention is not None:
        config["cfg"]["ssl_attention"] = ssl_attention
    model = MTSidon(config["cfg"], initialize_pretrained=False)
    state = load_file(str(directory / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.startswith(DIARIZER_PREFIX)]
    if unexpected or missing:
        raise ValueError(f"{directory} does not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    load_diarizer_weights(model, diarizer_file(directory, diarizer))
    return model.to(map_location).eval()


def load_model(path, map_location: str | torch.device = "cpu", diarizer=None, ssl_attention: str | None = None):
    """An MT-Sidon model in eval mode from a release directory or a training checkpoint (.ckpt, which holds the
    diarizer's weights and runs with its own attention backend)."""
    from sidon.model.mtsidon.lightning_module import MTSidon

    path = Path(path)
    if path.is_dir():
        return load_release(path, map_location, diarizer, ssl_attention)
    model = MTSidon.load_from_checkpoint(str(path), map_location="cpu", initialize_pretrained=False)
    return model.to(map_location).eval()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="MT-Sidon training checkpoint (.ckpt)")
    parser.add_argument("--out", type=Path, required=True, help="release directory to write")
    parser.add_argument("--diarizer", type=Path, help="Nemotron-3-Diarization.nemo, to check that the release reloads")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty")
    model = load_model(args.checkpoint)
    step = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False).get("global_step")
    save_release(model, args.out, step)
    reloaded = load_release(args.out, diarizer=args.diarizer)
    expected = model.state_dict()
    if any(not torch.equal(value, expected[key]) for key, value in reloaded.state_dict().items()):
        raise RuntimeError("The release does not reload to the checkpoint's weights")
    print(f"Wrote {args.out} (global step {step})")


if __name__ == "__main__":
    main()
