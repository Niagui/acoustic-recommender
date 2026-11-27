from __future__ import annotations

import json
import shutil
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .audio import decode_example_audio, safe_filename
from .paths import PLAYLISTS_DIR


def export_playlists(
    playlists: list[dict[str, Any]],
    data_items: list[dict[str, Any]],
    out_dir: str | Path = PLAYLISTS_DIR,
    target_sr: int = 44_100,
    clip_seconds: int | float | None = 30,
    clear_existing: bool = True,
) -> list[dict[str, Any]]:
    """Write ranked playlist clips to disk as WAV files.

    Input:
    - playlists: list of playlist dicts; each item entry must include at least `index`.
    - data_items: original dataset rows indexed by playlist item `index`.
    - out_dir: destination root directory.
    - target_sr: output WAV sample rate in Hz.
    - clip_seconds: optional max duration per exported clip.
    - clear_existing: remove `out_dir` before writing when True.

    Output:
    - list of export summaries, one per playlist:
      - `playlist_rank` (int), `playlist_score` (float), `directory` (str), `files` (list[str]),
        `metadata_path` (str).
    """
    out_root = Path(out_dir)
    if clear_existing and out_root.exists():
        # Start from a clean export tree for deterministic outputs.
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    exported: list[dict[str, Any]] = []

    for p_rank, playlist in enumerate(playlists, start=1):
        p_score = float(playlist.get("playlist_score", 0.0))
        p_retrieval_score = float(playlist.get("retrieval_score", 0.0))
        p_diversity_penalty = float(playlist.get("diversity_penalty", 0.0))
        p_dir = out_root / f"playlist_{p_rank:02d}"
        p_dir.mkdir(parents=True, exist_ok=True)

        files: list[str] = []
        item_metadata: list[dict[str, Any]] = []
        for c_rank, item in enumerate(playlist.get("items", []), start=1):
            idx = int(item["index"])
            if idx < 0 or idx >= len(data_items):
                print(f"skip playlist {p_rank} clip {c_rank}: invalid index={idx}")
                continue

            label = str(item.get("label", f"item_{idx}"))
            example = data_items[idx]
            audio, sr = decode_example_audio(example)

            if audio.ndim > 1:
                # Export path expects mono clips.
                audio = audio.mean(axis=1)

            if sr != target_sr:
                # Resample with reduced factors to avoid unnecessary large ratios.
                common = gcd(sr, target_sr)
                audio = resample_poly(audio, target_sr // common, sr // common).astype(np.float32)

            if clip_seconds is not None:
                audio = audio[: int(target_sr * clip_seconds)]

            peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
            if peak > 1.0:
                # Normalize peaks before 16-bit quantization to prevent clipping.
                audio = audio / peak

            filename = f"{c_rank:02d}_{safe_filename(label)}_{idx:04d}.wav"
            file_path = p_dir / filename
            sf.write(file_path, audio, target_sr, subtype="PCM_16")
            files.append(str(file_path))
            item_metadata.append(
                {
                    "rank": int(c_rank),
                    "index": int(idx),
                    "label": label,
                    "file_path": str(file_path),
                    "retrieval_score": float(item.get("retrieval_score", item.get("seed_score", 0.0))),
                    "diversity_penalty": float(item.get("diversity_penalty", 0.0)),
                    "selection_score": (
                        float(item["selection_score"])
                        if "selection_score" in item
                        else None
                    ),
                }
            )
            print(f"saved: {file_path}")

        metadata_path = p_dir / "playlist_meta.json"
        metadata_payload = {
            "playlist_rank": int(p_rank),
            "playlist_score": p_score,
            "retrieval_score": p_retrieval_score,
            "diversity_penalty": p_diversity_penalty,
            "items": item_metadata,
        }
        metadata_path.write_text(
            json.dumps(metadata_payload, indent=2),
            encoding="utf-8",
        )

        exported.append(
            {
                "playlist_rank": p_rank,
                "playlist_score": p_score,
                "directory": str(p_dir),
                "files": files,
                "metadata_path": str(metadata_path),
            }
        )

    return exported
