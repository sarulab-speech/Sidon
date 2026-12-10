"""Screen Expresso's improvised conversations for use as single-speaker material (CPU stage; decodes every file).

A conversation file is stereo at 48 kHz with one speaker per channel, and each channel is gated: it is digital zero
while its speaker is silent. A channel is usable as one speaker's speech when the gate does not cut into speech and
the channel does not carry the other speaker while both gates are open. Per file this stage measures:

* zero_share: per channel, the share of 10 ms frames that are exactly zero;
* both_open_share: the share of frames in which neither channel is all zero;
* rho_both_open: the peak normalised cross-correlation of the two channels (16 kHz, 150-3,800 Hz, lags within
  50 ms) over the frames where both are open, on at most 60 s of them; NaN with under 1 s of such frames;
* edges: per channel, for zero runs of at least 50 ms, the share whose neighbouring frame is within 20 dB of the
  channel's 95th-percentile frame level (cut_share: the frame before the run; onset_share: the frame after it).

kept() applies the rule the index uses: a file is kept when both channels have cut_share and onset_share of at most
EDGE_MAX and rho_both_open is at most RHO_MAX (or NaN). RHO_MAX is the largest value that was measured between
channels of different recordings, which cannot carry each other.

Input: --expresso DIR with data-*.tar.gz whose conversation members have "/conversational/" in their names.
Output: --out FILE, a JSON report with one entry per tar and file.

  python single/screen_expresso.py --expresso CORPORA/expresso --out WORK/expresso_screen.json --processes 8
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SR = 16000
HOP = 160
MAX_LAG = 800  # 50 ms
XCORR_S = 60.0
RAW_HOP = 480  # 10 ms at 48 kHz
EDGE_MAX = 0.05
RHO_MAX = 0.0304


def prepare(x: np.ndarray, rate: int) -> np.ndarray:
    """Both channels at 16 kHz, band-passed to 150-3,800 Hz."""
    from scipy.signal import butter, resample_poly, sosfiltfilt

    if rate != SR:
        x = resample_poly(x, SR, rate, axis=0)
    sos = butter(4, [150, 3800], btype="band", fs=SR, output="sos")
    return sosfiltfilt(sos, x, axis=0).astype(np.float32)


def xcorr_peak(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    """(peak of the normalised cross-correlation within MAX_LAG, its lag) over the samples of the masked frames."""
    from scipy.signal import correlate

    keep = np.repeat(mask, HOP)[: min(len(x), len(y))]
    xs, ys = x[: len(keep)][keep], y[: len(keep)][keep]
    n = min(len(xs), int(XCORR_S * SR))
    if n < SR:
        return float("nan"), 0
    xs, ys = xs[:n].astype(np.float64), ys[:n].astype(np.float64)
    full = correlate(xs, ys, mode="full", method="fft")
    mid = len(ys) - 1
    window = full[mid - MAX_LAG: mid + MAX_LAG + 1] / np.sqrt((xs ** 2).sum() * (ys ** 2).sum() + 1e-12)
    k = int(np.argmax(np.abs(window)))
    return float(abs(window[k])), k - MAX_LAG


def open_frames(raw: np.ndarray) -> np.ndarray:
    """[frames] True where the 10 ms frame of a raw channel is not all exactly zero."""
    frames = raw[: len(raw) // RAW_HOP * RAW_HOP].reshape(-1, RAW_HOP)
    return np.abs(frames).max(1) > 0


def edges(raw: np.ndarray, is_open: np.ndarray) -> dict:
    """The gate edges of one channel: zero runs of at least 5 frames, and the shares whose neighbouring frame is
    near the speech level."""
    frames = raw[: len(raw) // RAW_HOP * RAW_HOP].reshape(-1, RAW_HOP).astype(np.float64)
    db = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    level = np.percentile(db[is_open], 95) if is_open.any() else -120.0
    padded = np.concatenate([[1], is_open.astype(np.int8), [1]])
    d = np.diff(padded)
    starts, ends = np.flatnonzero(d == -1), np.flatnonzero(d == 1)
    keep = (ends - starts) >= 5
    starts, ends = starts[keep], ends[keep]
    cut = [db[a - 1] > level - 20 for a in starts if a > 0]
    onset = [db[b] > level - 20 for b in ends if b < len(db)]
    return {"zero_runs": int(len(starts)), "cut_share": round(float(np.mean(cut)), 4) if cut else None,
            "onset_share": round(float(np.mean(onset)), 4) if onset else None}


def rho_open(x: np.ndarray, y: np.ndarray, both: np.ndarray) -> float:
    n = min(len(x), len(y)) // HOP
    mask = both[:n]
    return xcorr_peak(x[: n * HOP], y[: n * HOP], mask)[0] if mask.sum() >= 100 else float("nan")


def measure(raw: np.ndarray, rate: int) -> dict:
    """The measures of one stereo 48 kHz file ([N, 2] float32)."""
    o0, o1 = open_frames(raw[:, 0]), open_frames(raw[:, 1])
    n = min(len(o0), len(o1))
    both = o0[:n] & o1[:n]
    bp = prepare(raw, rate)
    return {"seconds": round(len(raw) / rate, 1),
            "zero_share": [round(float(1 - o0.mean()), 4), round(float(1 - o1.mean()), 4)],
            "both_open_share": round(float(both.mean()), 4),
            "rho_both_open": round(rho_open(bp[:, 0], bp[:, 1], both), 4),
            "edges": [edges(raw[:, 0], o0), edges(raw[:, 1], o1)]}


def screen_tar(path: Path) -> dict:
    import soundfile

    files = []
    with tarfile.open(path, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or "/conversational/" not in member.name:
                continue
            raw, rate = soundfile.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32", always_2d=True)
            if raw.shape[1] != 2 or rate != 48000:
                continue
            files.append({"name": member.name, **measure(raw, rate)})
    return {"tar": path.name, "files": files}


def kept(report: dict) -> set[str]:
    """The member names of the conversations that pass the rule (module docstring)."""
    keep = set()
    for tar in report["tars"]:
        for f in tar["files"]:
            edges_ok = all((e["cut_share"] or 0) <= EDGE_MAX and (e["onset_share"] or 0) <= EDGE_MAX
                           for e in f["edges"])
            rho = f["rho_both_open"]
            if edges_ok and not (rho == rho and rho > RHO_MAX):  # rho != rho: NaN, too little joint speech to test
                keep.add(f["name"])
    return keep


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--expresso", type=Path, required=True, help="directory with Expresso's data-*.tar.gz")
    parser.add_argument("--out", type=Path, required=True, help="the JSON report")
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args(argv)
    tars = sorted(args.expresso.glob("data-*.tar.gz"))
    if not tars:
        raise SystemExit(f"No data-*.tar.gz in {args.expresso}")
    with Pool(args.processes) as pool:
        results = [r for r in pool.imap_unordered(screen_tar, tars) if r["files"]]
    report = {"edge_max": EDGE_MAX, "rho_max": RHO_MAX, "tars": sorted(results, key=lambda r: r["tar"])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    files = sum(len(r["files"]) for r in results)
    print(json.dumps({"files": files, "kept": len(kept(report))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
