from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.amp import autocast

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from clap_modules.audio import process_file_audio, safe_filename
    from clap_modules.models import (
        ModelBundle,
        detect_device,
        load_models,
        pool_mert_hidden,
        to_model_device,
    )
    from clap_modules.paths import SONGS_DIR, SONGS_MERT_INDEX_PATH, USER_HISTORY_GTZAN_DIR
    from clap_modules.progress import tqdm
else:
    from .audio import process_file_audio, safe_filename
    from .models import ModelBundle, detect_device, load_models, pool_mert_hidden, to_model_device
    from .paths import SONGS_DIR, SONGS_MERT_INDEX_PATH, USER_HISTORY_GTZAN_DIR
    from .progress import tqdm

DEFAULT_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D matrix.

    Input:
    - arr: numeric array shape `(N, D)`.

    Output:
    - float32 array shape `(N, D)` with unit-norm rows.
    """
    # Epsilon keeps zero-energy rows from producing NaNs.
    denom = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return (arr / denom).astype(np.float32)


def discover_audio_paths(
    songs_root: str | Path = SONGS_DIR,
    supported_audio_exts: set[str] | None = None,
) -> list[Path]:
    """Collect local audio files from a root directory.

    Input:
    - songs_root: root folder to scan recursively.
    - supported_audio_exts: optional set of lowercase file extensions.

    Output:
    - sorted list of file paths.
    """
    root = Path(songs_root)
    if not root.exists():
        raise FileNotFoundError(f"songs root does not exist: {root}")

    exts = supported_audio_exts or DEFAULT_AUDIO_EXTS
    paths = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    if not paths:
        raise RuntimeError(f"no supported audio files found under {root.resolve()}")
    return paths


def select_seed_path(paths: list[Path], keyword_label: str) -> Path:
    """Pick one seed file whose path text contains the keyword label.

    Input:
    - paths: candidate audio file paths.
    - keyword_label: case-insensitive text token to match.

    Output:
    - one matching path (first in sorted order).
    """
    needle = keyword_label.strip().lower()
    if not needle:
        raise ValueError("keyword_label must be a non-empty string")

    for path in paths:
        if needle in str(path).lower():
            return path

    raise RuntimeError(f"could not find any audio path containing label: {keyword_label!r}")


def _embed_mert_paths(
    paths: list[Path],
    models: ModelBundle,
    sample_rate: int = 24_000,
    max_seconds: int | float | None = 10,
    batch_size: int = 16,
) -> np.ndarray:
    """Build normalized MERT embeddings for local audio paths.

    Input:
    - paths: list of audio file paths.
    - models: loaded model bundle.
    - sample_rate: waveform rate expected by MERT feature extractor.
    - max_seconds: optional clip length cap used by audio preprocessing.
    - batch_size: number of files per forward pass.

    Output:
    - float32 array shape `(len(paths), D_mert)` with unit-norm rows.
    """
    if not paths:
        raise ValueError("paths must not be empty")

    mert_dtype = next(models.mert_model.parameters()).dtype
    autocast_device = "cuda" if models.device.type == "cuda" else "cpu"
    all_embs: list[np.ndarray] = []
    total_batches = (len(paths) + batch_size - 1) // batch_size

    for start in tqdm(
        range(0, len(paths), batch_size),
        total=total_batches,
        desc="Embedding songs (MERT)",
        unit="batch",
    ):
        batch_paths = paths[start : start + batch_size]
        # Preprocess to a uniform sample-rate/length before feature extraction.
        waves = [
            process_file_audio(
                path,
                target_sr=sample_rate,
                seconds=max_seconds,
            )
            for path in batch_paths
        ]

        with torch.no_grad():
            inputs = models.mert_feature_extractor(
                waves,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True,
            )
            inputs = to_model_device(inputs, models.device, mert_dtype)
            with autocast(
                device_type=autocast_device,
                enabled=(models.device.type == "cuda"),
            ):
                mert_out = models.mert_model(**inputs)
            hidden = mert_out.last_hidden_state
            mask = inputs.get("attention_mask")
            emb = pool_mert_hidden(hidden, mask, models.mert_model)

        all_embs.append(emb.detach().cpu().float().numpy())

    mert_embeddings = np.concatenate(all_embs, axis=0).astype(np.float32)
    return _normalize_rows(mert_embeddings)


def load_or_build_mert_index(
    audio_paths: list[Path],
    models: ModelBundle,
    cache_path: str | Path = SONGS_MERT_INDEX_PATH,
    sample_rate: int = 24_000,
    max_seconds: int | float | None = 10,
    batch_size: int = 16,
) -> tuple[list[Path], np.ndarray]:
    """Load cached MERT embeddings or build and persist them.

    Input:
    - audio_paths: ordered list of candidate files.
    - models: loaded model bundle.
    - cache_path: `.npz` file containing `paths` and `mert`.
    - sample_rate/max_seconds/batch_size: embedding parameters for cache misses.

    Output:
    - tuple `(paths, mert_embeddings)` where `paths` aligns row-wise to embeddings.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    current_paths = [str(path) for path in audio_paths]

    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                cached_paths = [str(path) for path in data["paths"].tolist()]
                cached_mert = np.asarray(data["mert"], dtype=np.float32)
            # Reuse cache only when file ordering exactly matches current discovery.
            if cached_paths == current_paths and cached_mert.shape[0] == len(cached_paths):
                print(f"Loaded cached MERT index: {cache_path}")
                return [Path(path) for path in cached_paths], _normalize_rows(cached_mert)
            print("Cached MERT index mismatch with current audio file list; rebuilding.")
        except Exception as exc:
            print(f"Failed to read cached MERT index ({cache_path}): {exc}; rebuilding.")

    mert_embeddings = _embed_mert_paths(
        paths=audio_paths,
        models=models,
        sample_rate=sample_rate,
        max_seconds=max_seconds,
        batch_size=batch_size,
    )

    np.savez_compressed(
        cache_path,
        paths=np.array(current_paths),
        mert=mert_embeddings,
    )
    print(f"Saved MERT index: {cache_path}")
    return audio_paths, mert_embeddings


def _make_unique_dir(base_dir: Path) -> Path:
    """Create a unique output directory by suffixing when needed."""
    if not base_dir.exists():
        base_dir.mkdir(parents=True, exist_ok=False)
        return base_dir

    for i in range(2, 1_000):
        candidate = base_dir.parent / f"{base_dir.name}_{i:02d}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate

    raise RuntimeError(f"failed to create a unique output directory for {base_dir}")


def build_user_history_from_keyword(
    keyword_label: str = "jazz",
    songs_root: str | Path = SONGS_DIR,
    output_root: str | Path = USER_HISTORY_GTZAN_DIR,
    index_cache_path: str | Path = SONGS_MERT_INDEX_PATH,
    top_k: int = 10,
    sample_rate: int = 24_000,
    max_seconds: int | float | None = 10,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Build user history from one keyword-matched seed via nearest MERT neighbors.

    Workflow:
    1. Find one seed file whose path contains `keyword_label`.
    2. Compute cosine similarities in MERT embedding space against all local songs.
    3. Copy the seed + top-k nearest files into a dedicated output folder.

    Input:
    - keyword_label: hardcoded/user-provided text label to match one seed sample.
    - songs_root: root folder containing source audio files.
    - output_root: parent folder for exported history files.
    - index_cache_path: `.npz` cache path for MERT embeddings.
    - top_k: number of nearest neighbors to export (excluding the seed itself).
    - sample_rate/max_seconds/batch_size: MERT embedding parameters.

    Output:
    - dict with summary fields and per-neighbor metadata.
    """
    all_paths = discover_audio_paths(songs_root=songs_root)
    seed_path = select_seed_path(all_paths, keyword_label=keyword_label)

    device = detect_device()
    print(f"device={device}")
    models = load_models(device=device)

    index_paths, mert_embeddings = load_or_build_mert_index(
        audio_paths=all_paths,
        models=models,
        cache_path=index_cache_path,
        sample_rate=sample_rate,
        max_seconds=max_seconds,
        batch_size=batch_size,
    )

    path_to_idx = {str(path): i for i, path in enumerate(index_paths)}
    seed_idx = path_to_idx.get(str(seed_path))
    if seed_idx is None:
        raise RuntimeError(f"seed path not found in MERT index: {seed_path}")

    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    # Cosine similarity to seed because index rows are L2-normalized.
    scores = mert_embeddings @ mert_embeddings[seed_idx]
    rank_idx = np.argsort(-scores)
    neighbor_count = min(int(top_k), max(0, len(index_paths) - 1))
    if neighbor_count == 0:
        raise RuntimeError("not enough audio files to retrieve nearest neighbors")

    neighbors: list[dict[str, Any]] = []
    for idx in rank_idx:
        i = int(idx)
        if i == seed_idx:
            continue
        neighbors.append(
            {
                "index": i,
                "source_path": str(index_paths[i]),
                "score": float(scores[i]),
            }
        )
        if len(neighbors) >= neighbor_count:
            break

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    label_slug = safe_filename(keyword_label, max_len=48)
    history_dir = _make_unique_dir(output_root / f"user_history_{label_slug}")

    seed_copy = history_dir / f"00_seed_{safe_filename(seed_path.stem)}{seed_path.suffix.lower()}"
    shutil.copy2(seed_path, seed_copy)

    for rank, item in enumerate(neighbors, start=1):
        src = Path(item["source_path"])
        dst = history_dir / f"{rank:02d}_{safe_filename(src.stem)}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        item["rank"] = rank
        item["copied_path"] = str(dst)

    meta = {
        "keyword_label": keyword_label,
        "seed_path": str(seed_path),
        "seed_copy_path": str(seed_copy),
        "songs_root": str(Path(songs_root).resolve()),
        "index_cache_path": str(Path(index_cache_path).resolve()),
        "history_dir": str(history_dir.resolve()),
        "neighbor_count": len(neighbors),
        "neighbors": neighbors,
    }
    meta_path = history_dir / "history_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"seed: {seed_path}")
    print(f"history folder: {history_dir}")
    print(f"metadata: {meta_path}")
    return meta


def main() -> None:
    """Entrypoint with a hardcoded keyword label."""
    hardcoded_keyword_label = "jazz"
    result = build_user_history_from_keyword(keyword_label=hardcoded_keyword_label)
    print(f"Copied {result['neighbor_count']} nearest audio files")


if __name__ == "__main__":
    main()
