from __future__ import annotations

import io
import re
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly


def _to_float32_mono(audio: np.ndarray) -> np.ndarray:
    """Convert arbitrary PCM/float waveform arrays to mono float32 in [-1, 1]-like scale."""
    arr = np.asarray(audio)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = max(abs(info.min), abs(info.max))
        arr = arr.astype(np.float32) / float(scale if scale > 0 else 1)
    else:
        arr = arr.astype(np.float32)
    return arr.astype(np.float32)


def _read_audio_path(path: str | Path) -> tuple[np.ndarray, int]:
    """Read audio from a file path with a WAV-only scipy fallback when soundfile is unavailable."""
    target = Path(path)
    try:
        audio, sr = sf.read(str(target), dtype="float32")
        return _to_float32_mono(audio), int(sr)
    except Exception:
        # `soundfile` may be missing in lightweight environments; fall back for WAV assets.
        if target.suffix.lower() not in {".wav", ".wave"}:
            raise
        sr, audio = wavfile.read(str(target))
        return _to_float32_mono(audio), int(sr)


def decode_example_audio(example: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Decode an in-memory dataset audio record to mono waveform.

    Input:
    - example: dict with `audio` payload as encoded bytes, decoded array metadata, or path.

    Output:
    - (audio, sr): audio is float32 numpy array of shape `(num_samples,)`; sr is int sample rate.
    """
    field = example.get("audio")
    if field is None:
        field = example.get("file_name")
    if field is None:
        raise KeyError("Expected dataset row to contain `audio` or `file_name` field.")

    if isinstance(field, dict):
        if field.get("bytes") is not None:
            # Common streaming dataset payload shape: raw encoded bytes.
            audio, sr = sf.read(io.BytesIO(field["bytes"]), dtype="float32")
        elif field.get("array") is not None and field.get("sampling_rate") is not None:
            # Already-decoded in-memory array branch.
            audio = np.asarray(field["array"], dtype=np.float32)
            sr = int(field["sampling_rate"])
        elif field.get("path") is not None:
            audio, sr = _read_audio_path(field["path"])
        else:
            raise ValueError("Unsupported audio payload dict format in dataset row.")
    elif isinstance(field, (str, Path)):
        audio, sr = _read_audio_path(field)
    else:
        raise ValueError(f"Unsupported audio payload type: {type(field)!r}")

    audio = _to_float32_mono(audio)
    return audio.astype(np.float32), int(sr)


def process_audio(
    example: dict[str, Any],
    target_sr: int = 48_000,
    seconds: int | float | None = 10,
) -> np.ndarray:
    """Decode, resample, and length-normalize one dataset example waveform.

    Input:
    - example: dataset row dict containing `audio` data or audio path metadata.
    - target_sr: desired sample rate in Hz.
    - seconds: clip duration; if positive, output is padded/truncated to `target_sr * seconds`.

    Output:
    - float32 numpy array shaped `(target_len,)` when `seconds` is set, otherwise `(num_samples,)`.
    """
    audio, sr = decode_example_audio(example)

    if sr != target_sr:
        # Reduce resampling ratio with GCD before polyphase conversion.
        common = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // common, sr // common).astype(np.float32)

    if seconds is not None and seconds > 0:
        target_len = int(target_sr * seconds)
        # Force fixed-length clips for batchable model inputs.
        if len(audio) > target_len:
            audio = audio[:target_len]
        elif len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))

    return audio.astype(np.float32)


def example_label(example: dict[str, Any], idx: int) -> str:
    """Choose a stable text label for one dataset example.

    Input:
    - example: dict that may contain one of
      `caption/ytid/title/track/song/name/id/uid/_local_idx`.
    - idx: fallback integer position in the current batch/list.

    Output:
    - label string; either first available metadata field or `item_{idx}`.
    """
    for key in ["caption", "ytid", "title", "track", "song", "name", "id", "uid", "_local_idx"]:
        if key in example and example[key] is not None:
            return str(example[key])
    return f"item_{idx}"


def collate_decode(
    batch_examples: list[dict[str, Any]],
    clap_sr: int = 48_000,
    mert_sr: int = 24_000,
    seconds: int | float | None = 10,
) -> dict[str, Any]:
    """Convert a batch of dataset rows into CLAP/MERT-ready audio lists.

    Input:
    - batch_examples: list of dataset dict rows, each with audio bytes.
    - clap_sr/mert_sr: target sample rates used for each model branch.
    - seconds: optional fixed clip length for both branches.

    Output:
    - dict with:
      - `labels`: list[str] of length `B`,
      - `clap_audios`: list[np.ndarray] length `B`, each `(N_clap,)`,
      - `mert_audios`: list[np.ndarray] length `B`, each `(N_mert,)`.
    """
    # Decode twice because CLAP and MERT expect different sample rates.
    clap_audios = [process_audio(ex, target_sr=clap_sr, seconds=seconds) for ex in batch_examples]
    mert_audios = [process_audio(ex, target_sr=mert_sr, seconds=seconds) for ex in batch_examples]
    labels = [example_label(ex, i) for i, ex in enumerate(batch_examples)]
    return {
        "labels": labels,
        "clap_audios": clap_audios,
        "mert_audios": mert_audios,
    }


def load_file_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a local audio file as mono float32 waveform.

    Input:
    - path: path-like value pointing to a readable audio file.

    Output:
    - (audio, sr): audio is float32 numpy array shape `(num_samples,)`; sr is int sample rate.
    """
    audio, sr = _read_audio_path(path)
    return _to_float32_mono(audio), int(sr)


def process_file_audio(
    path: str | Path,
    target_sr: int = 48_000,
    seconds: int | float | None = 10,
) -> np.ndarray:
    """Load, resample, and length-normalize one local audio file.

    Input:
    - path: local file path.
    - target_sr: desired output sample rate in Hz.
    - seconds: optional fixed duration; positive values enforce exact sample length.

    Output:
    - float32 numpy array shape `(target_len,)` when `seconds` is set, else `(num_samples,)`.
    """
    audio, sr = load_file_audio(path)
    if sr != target_sr:
        # Keep conversion deterministic across arbitrary source sample rates.
        common = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // common, sr // common).astype(np.float32)

    if seconds is not None and seconds > 0:
        target_len = int(target_sr * seconds)
        # Pad/truncate to fixed length for aligned embedding dimensions.
        if len(audio) > target_len:
            audio = audio[:target_len]
        elif len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))

    return audio.astype(np.float32)


def safe_filename(text: Any, max_len: int = 80) -> str:
    """Convert arbitrary text into a filesystem-safe short filename token.

    Input:
    - text: value to sanitize (converted to string).
    - max_len: maximum output character length.

    Output:
    - sanitized ASCII-ish filename segment string with unsafe chars replaced by `_`.
    """
    # Keep filenames portable by whitelisting a conservative character set.
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._")
    if not value:
        value = "track"
    return value[:max_len]
