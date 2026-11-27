#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import torch

from clap_modules.paths import (
    AUDIO_INDEX_PATH,
    DISLIKED_REFERENCE_FOLDER,
    MUSICCAPS_AUDIO_DIR,
    PLAYLISTS_DIR,
    USER_HISTORY_FOLDER,
)

DEFAULT_CLAP_MODEL_ID = "laion/clap-htsat-unfused"
AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".m4a",
    ".aac",
    ".aif",
    ".aiff",
}

ALPHA_VALUES = [0.72]   #best: 0.72
GAMMA_VALUES = [0.9]    #0.9
LAMBDA_VALUES = [0.1]   #0.1
NUM_PLAYLISTS_VALUES = [3]
PLAYLIST_SIZE_VALUES = [10]
CANDIDATE_POOL_SIZE_VALUES = [120]
ENTROPY_SIGMA_VALUES = [0.0]
PREF_NORM_MODE_VALUES = ["independent_minmax_then_contrastive"]

DEFAULT_OUTPUT_JSON_PATH = PLAYLISTS_DIR / "search_results.json"
DEFAULT_EXPORT_AUDIO_DIR = PLAYLISTS_DIR
DEFAULT_MUSICCAPS_AUDIO_DIR = MUSICCAPS_AUDIO_DIR

# Baseline profile used for automatic MAD evaluation on every run.
BASELINE_ALPHA = 1.0
BASELINE_GAMMA = 0.0
BASELINE_LAMBDA = 0.0
BASELINE_NUM_PLAYLISTS = 3
BASELINE_PLAYLIST_SIZE = 10
BASELINE_CANDIDATE_POOL_SIZE = 120
BASELINE_ENTROPY_SIGMA = 0.0
BASELINE_PREF_NORM_MODE = "independent_minmax_then_contrastive"


def _active_system_hparams() -> dict[str, float | int | str]:
    """Return the active system hyperparameters (first value from each global list)."""
    required_lists: list[tuple[str, list[Any]]] = [
        ("ALPHA_VALUES", ALPHA_VALUES),
        ("GAMMA_VALUES", GAMMA_VALUES),
        ("LAMBDA_VALUES", LAMBDA_VALUES),
        ("NUM_PLAYLISTS_VALUES", NUM_PLAYLISTS_VALUES),
        ("PLAYLIST_SIZE_VALUES", PLAYLIST_SIZE_VALUES),
        ("CANDIDATE_POOL_SIZE_VALUES", CANDIDATE_POOL_SIZE_VALUES),
        ("ENTROPY_SIGMA_VALUES", ENTROPY_SIGMA_VALUES),
        ("PREF_NORM_MODE_VALUES", PREF_NORM_MODE_VALUES),
    ]
    for name, values in required_lists:
        if not values:
            raise ValueError(f"{name} must contain at least one value")
    return {
        "alpha": float(ALPHA_VALUES[0]),
        "gamma": float(GAMMA_VALUES[0]),
        "lambda": float(LAMBDA_VALUES[0]),
        "num_playlists": int(NUM_PLAYLISTS_VALUES[0]),
        "playlist_size": int(PLAYLIST_SIZE_VALUES[0]),
        "candidate_pool_size": int(CANDIDATE_POOL_SIZE_VALUES[0]),
        "entropy_sigma": float(ENTROPY_SIGMA_VALUES[0]),
        "pref_norm_mode": str(PREF_NORM_MODE_VALUES[0]),
    }


def _canonical_path(path_value: str | Path) -> str:
    path_obj = Path(path_value).expanduser()
    try:
        return str(path_obj.resolve())
    except Exception:
        return str(path_obj.absolute())


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    """L2-normalize each row of an embedding matrix."""
    # Small epsilon avoids division-by-zero for silent/degenerate rows.
    denom = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return (arr / denom).astype(np.float32)


def _normalize_vector(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a single embedding vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    # Keep query vector on the same cosine-similarity scale as index rows.
    return arr / (np.linalg.norm(arr) + 1e-12)


def _to_device(inputs: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Move tensor values in a model input mapping onto the target device and dtype."""
    out: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if torch.is_floating_point(value):
                # Match model precision for floating tensors.
                out[key] = value.to(device=device, dtype=dtype)
            else:
                # Preserve integer/bool semantics for masks and token ids.
                out[key] = value.to(device=device)
        else:
            out[key] = value
    return out


def _process_file_audio(path: str | Path, target_sr: int, seconds: float | None) -> np.ndarray:
    """Load, mono-mix, resample, and length-normalize an audio file for CLAP queries."""
    sf = None
    try:
        import soundfile as sf  # type: ignore
    except Exception:
        sf = None

    try:
        from scipy.signal import resample_poly  # type: ignore
    except Exception as exc:
        raise RuntimeError("scipy is required for --query-audio") from exc

    path_obj = Path(path)
    try:
        if sf is None:
            raise ModuleNotFoundError("soundfile unavailable")
        audio, sr = sf.read(str(path_obj), dtype="float32")
    except Exception:
        try:
            from scipy.io import wavfile  # type: ignore
        except Exception as exc:
            raise RuntimeError("scipy.io.wavfile is required for WAV fallback in --query-audio") from exc
        if path_obj.suffix.lower() not in {".wav", ".wave"}:
            raise RuntimeError(
                "soundfile is required for non-WAV --query-audio inputs "
                "(WAV has scipy fallback)"
            )
        sr, audio = wavfile.read(str(path_obj))

    audio = np.asarray(audio)
    if audio.ndim > 1:
        # Collapse multi-channel queries to mono before embedding.
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        scale = max(abs(info.min), abs(info.max))
        audio = audio.astype(np.float32) / float(scale if scale > 0 else 1)
    else:
        audio = audio.astype(np.float32)

    sr = int(sr)
    if sr != int(target_sr):
        # Polyphase resampling uses reduced rational factors for numerical stability.
        common = gcd(sr, int(target_sr))
        audio = resample_poly(audio, int(target_sr) // common, sr // common).astype(np.float32)

    if seconds is not None and seconds > 0:
        target_len = int(float(target_sr) * float(seconds))
        # Enforce fixed-length clips so query features are shape-consistent.
        if len(audio) > target_len:
            audio = audio[:target_len]
        elif len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
    return audio.astype(np.float32)


def _extract_items_from_npz(
    stored: np.lib.npyio.NpzFile,
    index_path: Path,
) -> tuple[list[str], dict[str, list[str]], str]:
    keys = set(stored.files)
    if "labels" in keys:
        return [str(x) for x in stored["labels"].tolist()], {}, "labels"
    if "paths" in keys:
        metadata: dict[str, list[str]] = {}
        if "genres" in keys:
            metadata["genres"] = [str(x) for x in stored["genres"].tolist()]
        return [str(x) for x in stored["paths"].tolist()], metadata, "paths"
    raise KeyError(
        f"index {index_path} must include either 'labels' or 'paths'; "
        f"found keys={sorted(keys)}"
    )


def _load_clap_index(
    index_path: Path,
) -> tuple[list[str], np.ndarray, dict[str, list[str]], np.ndarray | None, str]:
    """Load a CLAP index with optional MERT rows and validate shape consistency."""
    with np.load(index_path, allow_pickle=False) as stored:
        keys = set(stored.files)
        if "clap" not in keys:
            raise KeyError(f"index {index_path} has no 'clap' array; found keys={sorted(keys)}")

        clap = np.asarray(stored["clap"], dtype=np.float32)
        mert = np.asarray(stored["mert"], dtype=np.float32) if "mert" in keys else None
        items, metadata, item_key = _extract_items_from_npz(stored=stored, index_path=index_path)

    if clap.ndim != 2:
        raise ValueError(f"'clap' must be 2D, got shape {clap.shape}")
    if len(items) != clap.shape[0]:
        raise ValueError(
            "row count mismatch between item labels/paths and clap embeddings: "
            f"{len(items)} vs {clap.shape[0]}"
        )
    for field, values in metadata.items():
        if len(values) != len(items):
            raise ValueError(
                f"metadata field '{field}' length mismatch: {len(values)} vs {len(items)}"
            )
    if mert is not None:
        if mert.ndim != 2:
            raise ValueError(f"'mert' must be 2D when present, got shape {mert.shape}")
        if mert.shape[0] != len(items):
            raise ValueError(
                "row count mismatch between item labels/paths and mert embeddings: "
                f"{len(items)} vs {mert.shape[0]}"
            )

    # Pre-normalize index rows so dot-products equal cosine similarity.
    normalized_mert = _normalize_rows(mert) if mert is not None else None
    return items, _normalize_rows(clap), metadata, normalized_mert, item_key


def _load_aligned_mert_index(index_path: Path, items: list[str]) -> np.ndarray:
    """Load a standalone MERT index and align rows to the CLAP index item ordering."""
    with np.load(index_path, allow_pickle=False) as stored:
        keys = set(stored.files)
        if "mert" not in keys:
            raise KeyError(f"MERT index {index_path} has no 'mert' array; found keys={sorted(keys)}")
        mert = np.asarray(stored["mert"], dtype=np.float32)
        mert_items, _, _ = _extract_items_from_npz(stored=stored, index_path=index_path)

    if mert.ndim != 2:
        raise ValueError(f"'mert' must be 2D, got shape {mert.shape}")
    if len(mert_items) != mert.shape[0]:
        raise ValueError(
            "row count mismatch between labels/paths and mert embeddings in standalone mert index: "
            f"{len(mert_items)} vs {mert.shape[0]}"
        )

    item_to_idx: dict[str, int] = {}
    for idx, value in enumerate(mert_items):
        if value not in item_to_idx:
            item_to_idx[value] = idx

    missing = [value for value in items if value not in item_to_idx]
    if missing:
        missing_preview = ", ".join(repr(x) for x in missing[:5])
        raise ValueError(
            f"standalone MERT index is missing {len(missing)} item(s) from CLAP index "
            f"(first few: {missing_preview})"
        )

    aligned = mert[np.asarray([item_to_idx[value] for value in items], dtype=np.int64)]
    return _normalize_rows(aligned)


def _find_default_sidecar_mert_index(clap_index_path: Path) -> Path | None:
    """Try common sidecar naming conventions for split CLAP/MERT index outputs."""
    if clap_index_path.name == "songs_embed_clap.npz":
        candidate = clap_index_path.with_name("songs_embed_mert.npz")
        if candidate.exists():
            return candidate
    return None


def _collect_reference_indices_from_history_meta(
    reference_folder: Path,
    item_count: int,
) -> list[int]:
    """Resolve reference row indices from `history_meta.json` local_idx entries."""
    meta_path = reference_folder / "history_meta.json"
    if not meta_path.exists() or not meta_path.is_file():
        return []
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    songs = payload.get("songs")
    if not isinstance(songs, list):
        return []

    out: list[int] = []
    seen: set[int] = set()
    for row in songs:
        if not isinstance(row, dict):
            continue
        local_idx = row.get("local_idx")
        if local_idx is None:
            continue
        try:
            idx = int(local_idx)
        except Exception:
            continue
        if idx < 0 or idx >= item_count or idx in seen:
            continue
        out.append(idx)
        seen.add(idx)
    return out


def _collect_reference_indices(
    items: list[str],
    reference_folder: Path,
    allow_history_meta: bool,
) -> tuple[list[int], str]:
    """Resolve in-index row indices for files found under the reference folder."""
    if not reference_folder.exists() or not reference_folder.is_dir():
        return [], "missing_folder"

    index_path_to_idx: dict[str, int] = {}
    for idx, item in enumerate(items):
        path_key = _canonical_path(item)
        index_path_to_idx[path_key] = idx

    resolved: list[int] = []
    seen: set[int] = set()
    files = [
        p
        for p in reference_folder.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    files.sort(key=lambda p: str(p))
    for path in files:
        idx = index_path_to_idx.get(_canonical_path(path))
        if idx is None or idx in seen:
            continue
        resolved.append(idx)
        seen.add(idx)
    if resolved:
        return resolved, "path_match"

    # For label-based indexes (e.g. MusicCaps captions), use saved local_idx hints.
    if allow_history_meta:
        from_meta = _collect_reference_indices_from_history_meta(
            reference_folder=reference_folder,
            item_count=len(items),
        )
        if from_meta:
            return from_meta, "history_meta_local_idx"
    return [], "none"


def _musiccaps_audio_index_map(audio_dir: Path) -> dict[int, Path]:
    """Map MusicCaps row index -> cached audio path from local cache filenames."""
    if not audio_dir.exists() or not audio_dir.is_dir():
        return {}
    mapping: dict[int, Path] = {}
    pattern = re.compile(r"^\d+_item_(\d+)_")
    for path in audio_dir.iterdir():
        if not path.is_file():
            continue
        match = pattern.match(path.name)
        if not match:
            continue
        try:
            idx = int(match.group(1))
        except Exception:
            continue
        if idx not in mapping:
            mapping[idx] = path
    return mapping


def _build_export_data_items(
    items: list[str],
    item_key: str,
    musiccaps_audio_dir: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Build `data_items` compatible with `export_playlists` and count available rows."""
    data_items: list[dict[str, Any]] = [{} for _ in items]
    available = 0
    if item_key == "paths":
        for idx, item in enumerate(items):
            candidate = Path(item).expanduser()
            if not candidate.is_absolute():
                candidate = (Path.cwd() / candidate).resolve()
            if candidate.exists() and candidate.is_file():
                data_items[idx] = {"audio": str(candidate)}
                available += 1
        return data_items, available

    if item_key == "labels":
        mapping = _musiccaps_audio_index_map(audio_dir=musiccaps_audio_dir)
        for idx in range(len(items)):
            path = mapping.get(idx)
            if path is None:
                continue
            data_items[idx] = {"audio": str(path)}
            available += 1
        return data_items, available

    return data_items, available


def _safe_filename(text: Any, max_len: int = 80) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._")
    if not value:
        value = "track"
    return value[:max_len]


def _build_ranked_results(
    indices: np.ndarray,
    scores: np.ndarray,
    items: list[str],
    metadata: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Build ranked result rows from selected indices."""
    rows: list[dict[str, Any]] = []
    for rank, idx in enumerate(indices.tolist(), start=1):
        item = {
            "rank": rank,
            "index": int(idx),
            "score": float(scores[idx]),
            "item": items[idx],
        }
        if "genres" in metadata:
            item["genre"] = metadata["genres"][idx]
        rows.append(item)
    return rows


def _export_search_results_as_audio(
    results: list[dict[str, Any]],
    data_items: list[dict[str, Any]],
    out_dir: Path,
    target_sr: int,
    clip_seconds: float | None,
    playlist_subdir: str,
    clear_existing: bool,
) -> list[dict[str, Any]]:
    """Export search results as one playlist directory of WAV clips."""
    try:
        from scipy.io import wavfile  # type: ignore
    except Exception as exc:
        raise RuntimeError("scipy.io.wavfile is required for audio export") from exc

    out_root = Path(out_dir)
    if clear_existing and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    playlist_dir = out_root / str(playlist_subdir)
    playlist_dir.mkdir(parents=True, exist_ok=True)

    files: list[str] = []
    item_metadata: list[dict[str, Any]] = []
    for rank, row in enumerate(results, start=1):
        idx = int(row["index"])
        if idx < 0 or idx >= len(data_items):
            continue
        source = data_items[idx].get("audio")
        if source is None:
            continue

        try:
            audio = _process_file_audio(
                source,
                target_sr=int(target_sr),
                seconds=clip_seconds,
            )
        except Exception:
            continue
        if len(audio) == 0:
            continue

        peak = float(np.max(np.abs(audio)))
        if peak > 1.0:
            audio = audio / peak
        pcm16 = np.clip(audio, -1.0, 1.0)
        pcm16 = (pcm16 * 32767.0).astype(np.int16)

        label = str(row.get("item", f"item_{idx}"))
        filename = f"{rank:02d}_{_safe_filename(label)}_{idx:04d}.wav"
        out_path = playlist_dir / filename
        wavfile.write(str(out_path), int(target_sr), pcm16)
        files.append(str(out_path))
        item_metadata.append(
            {
                "rank": int(rank),
                "index": int(idx),
                "label": label,
                "file_path": str(out_path),
                "retrieval_score": float(row.get("score", 0.0)),
                "diversity_penalty": 0.0,
                "selection_score": float(row.get("score", 0.0)),
            }
        )
    if not files:
        return []

    playlist_score = float(np.mean([float(item["retrieval_score"]) for item in item_metadata]))
    metadata_path = playlist_dir / "playlist_meta.json"
    metadata_payload = {
        "playlist_rank": 1,
        "playlist_score": playlist_score,
        "retrieval_score": playlist_score,
        "diversity_penalty": 0.0,
        "items": item_metadata,
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return [
        {
            "playlist_rank": 1,
            "playlist_score": playlist_score,
            "directory": str(playlist_dir),
            "files": files,
            "metadata_path": str(metadata_path),
        }
    ]


def _compute_set_level_mad(
    candidate_indices: list[int],
    reference_indices: list[int],
    mert_embeddings: np.ndarray,
) -> dict[str, float | int] | None:
    """Compute Set-Level MAD as 1 - MAUVE over aligned MERT embedding sets."""
    unique_candidates = sorted({int(i) for i in candidate_indices if 0 <= int(i) < len(mert_embeddings)})
    unique_references = sorted({int(i) for i in reference_indices if 0 <= int(i) < len(mert_embeddings)})
    if not unique_candidates or not unique_references:
        return None

    try:
        import mauve  # type: ignore
    except Exception:
        return None

    cand = np.asarray(mert_embeddings[np.asarray(unique_candidates, dtype=np.int64)], dtype=np.float64)
    ref = np.asarray(mert_embeddings[np.asarray(unique_references, dtype=np.int64)], dtype=np.float64)
    result = mauve.compute_mauve(
        p_features=cand,
        q_features=ref,
        verbose=False,
    )
    mauve_value = float(result.mauve)
    return {
        "mauve": mauve_value,
        "mauve_divergence": float(1.0 - mauve_value),
        "candidate_count": int(len(unique_candidates)),
        "reference_count": int(len(unique_references)),
    }


def _select_top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Select top-k indices sorted descending by score."""
    top_k = int(min(int(k), len(scores)))
    if top_k <= 0:
        return np.asarray([], dtype=np.int64)
    if top_k == len(scores):
        return np.argsort(-scores)
    top_idx = np.argpartition(-scores, top_k - 1)[:top_k]
    return top_idx[np.argsort(-scores[top_idx])]


def _minmax(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    return (arr - lo) / (hi - lo + 1e-12)


def _top_k_mean_similarity(sim_matrix: np.ndarray, top_k: int = 3) -> np.ndarray:
    """Average strongest top-k similarities for each row."""
    if sim_matrix.ndim != 2:
        raise ValueError(f"sim_matrix must be 2D, got shape {sim_matrix.shape}")
    if sim_matrix.shape[1] == 0:
        return np.zeros((sim_matrix.shape[0],), dtype=np.float32)
    k = min(max(int(top_k), 1), sim_matrix.shape[1])
    if k == 1:
        return np.max(sim_matrix, axis=1).astype(np.float32)
    top = np.sort(sim_matrix, axis=1)[:, -k:]
    return np.mean(top, axis=1).astype(np.float32)


def _build_seed_scores(
    semantic_scores: np.ndarray,
    mert_embeddings: np.ndarray | None,
    positive_reference_indices: list[int],
    disliked_reference_indices: list[int],
    alpha: float,
    gamma: float,
) -> np.ndarray:
    """Blend semantic and preference signals using alpha/gamma late fusion."""
    scaled_text = _minmax(np.asarray(semantic_scores, dtype=np.float32))
    if mert_embeddings is None or not positive_reference_indices:
        return scaled_text.astype(np.float32)

    pos = mert_embeddings[np.asarray(positive_reference_indices, dtype=np.int64)]
    s_pos = _top_k_mean_similarity(mert_embeddings @ pos.T, top_k=3)

    if disliked_reference_indices:
        neg = mert_embeddings[np.asarray(disliked_reference_indices, dtype=np.int64)]
        s_neg = _top_k_mean_similarity(mert_embeddings @ neg.T, top_k=3)
    else:
        s_neg = np.zeros_like(s_pos, dtype=np.float32)

    s_pos_norm = _minmax(s_pos)
    s_neg_norm = _minmax(s_neg)
    s_pref_raw = s_pos_norm - float(gamma) * s_neg_norm
    scaled_pref = _minmax(s_pref_raw)

    alpha_value = float(np.clip(float(alpha), 0.0, 1.0))
    return (alpha_value * scaled_text + (1.0 - alpha_value) * scaled_pref).astype(np.float32)


def _select_candidate_indices(
    semantic_scores: np.ndarray,
    mert_embeddings: np.ndarray | None,
    positive_reference_indices: list[int],
    disliked_reference_indices: list[int],
    alpha: float,
    gamma: float,
    lambda_diversity: float,
    candidate_pool_size: int,
    entropy_sigma: float,
    target_candidate_count: int,
) -> np.ndarray:
    """Build candidate indices using fused seed scores and optional diversity selection."""
    target_k = int(max(int(target_candidate_count), 0))
    if target_k <= 0:
        return np.asarray([], dtype=np.int64)

    track_seed_scores = _build_seed_scores(
        semantic_scores=semantic_scores,
        mert_embeddings=mert_embeddings,
        positive_reference_indices=positive_reference_indices,
        disliked_reference_indices=disliked_reference_indices,
        alpha=float(alpha),
        gamma=float(gamma),
    )

    pool_n = int(min(max(int(candidate_pool_size), target_k), len(track_seed_scores)))
    if pool_n <= 0:
        return np.asarray([], dtype=np.int64)
    pool_idx = _select_top_indices(scores=track_seed_scores, k=pool_n)
    baseline_k = int(min(target_k, len(pool_idx)))
    if baseline_k <= 0:
        return np.asarray([], dtype=np.int64)

    if float(lambda_diversity) <= 0.0 or mert_embeddings is None:
        return np.asarray(pool_idx[:baseline_k], dtype=np.int64)

    available = [int(i) for i in pool_idx.tolist()]
    selected: list[int] = []
    while len(selected) < baseline_k and available:
        best_idx = available[0]
        best_score = float("-inf")
        for idx in available:
            penalty = 0.0
            if selected:
                penalty = float(np.max(mert_embeddings[int(idx)] @ mert_embeddings[np.asarray(selected, dtype=np.int64)].T))
            trial = float(track_seed_scores[int(idx)]) - float(lambda_diversity) * penalty
            if float(entropy_sigma) > 0.0:
                trial += float(np.random.normal(loc=0.0, scale=float(entropy_sigma)))
            if trial > best_score:
                best_score = trial
                best_idx = int(idx)
        selected.append(best_idx)
        available.remove(best_idx)
    return np.asarray(selected, dtype=np.int64)


def _select_baseline_candidate_indices(
    semantic_scores: np.ndarray,
    mert_embeddings: np.ndarray | None,
    positive_reference_indices: list[int],
    disliked_reference_indices: list[int],
    target_candidate_count: int,
) -> np.ndarray:
    """Baseline candidate selection wrapper."""
    return _select_candidate_indices(
        semantic_scores=semantic_scores,
        mert_embeddings=mert_embeddings,
        positive_reference_indices=positive_reference_indices,
        disliked_reference_indices=disliked_reference_indices,
        alpha=float(BASELINE_ALPHA),
        gamma=float(BASELINE_GAMMA),
        lambda_diversity=float(BASELINE_LAMBDA),
        candidate_pool_size=int(BASELINE_CANDIDATE_POOL_SIZE),
        entropy_sigma=float(BASELINE_ENTROPY_SIGMA),
        target_candidate_count=target_candidate_count,
    )


def _choose_seed_by_match(items: list[str], match_text: str) -> int:
    """Return the first index whose item label/path contains the provided substring."""
    needle = match_text.strip().lower()
    if not needle:
        raise ValueError("--seed-match must be non-empty")

    for idx, value in enumerate(items):
        if needle in value.lower():
            return idx
    raise RuntimeError(f"no index item contains substring: {match_text!r}")


def _choose_history_audio(history_folder: Path) -> Path:
    """Pick the first audio file from a user-history folder."""
    if not history_folder.exists():
        raise FileNotFoundError(f"user history folder not found: {history_folder}")
    if not history_folder.is_dir():
        raise NotADirectoryError(f"user history path is not a folder: {history_folder}")

    files = [
        p
        for p in history_folder.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    files.sort(key=lambda p: str(p))
    if not files:
        raise RuntimeError(
            f"no audio files found in user history folder: {history_folder} "
            f"(supported: {sorted(AUDIO_EXTENSIONS)})"
        )
    return files[0]


def _build_query_vector(
    args: argparse.Namespace,
    items: list[str],
    clap_embeddings: np.ndarray,
) -> tuple[np.ndarray, str, int | None]:
    """Build a normalized query vector from seed index/match, text, or query audio."""
    if args.seed_index is not None:
        seed_index = int(args.seed_index)
        if seed_index < 0 or seed_index >= len(items):
            raise IndexError(f"--seed-index out of bounds: {seed_index} not in [0, {len(items) - 1}]")
        # Fast path: reuse cached embedding directly and skip model loading.
        return clap_embeddings[seed_index], f"seed-index:{seed_index}", seed_index

    if args.seed_match is not None:
        seed_index = _choose_seed_by_match(items=items, match_text=args.seed_match)
        # Fast path: map matched row to its existing embedding.
        return clap_embeddings[seed_index], f"seed-match:{args.seed_match}", seed_index

    query_audio_path = args.query_audio
    if args.history_seed:
        query_audio_path = _choose_history_audio(Path(args.user_history_folder))
    if args.disliked_seed:
        query_audio_path = _choose_history_audio(Path(args.disliked_reference_folder))

    # Lazily import transformers so seed-based searches can run without it.
    try:
        from transformers import ClapModel, ClapProcessor  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "transformers is required for --query/--query-audio. "
            "Use --seed-index/--seed-match for pure cached-vector search."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"device={device}")
    processor = ClapProcessor.from_pretrained(args.clap_model_id)
    model = ClapModel.from_pretrained(args.clap_model_id, dtype=dtype).to(device).eval()

    with torch.no_grad():
        if args.query is not None:
            text_inputs = processor(text=[args.query], return_tensors="pt", padding=True)
            text_inputs = _to_device(text_inputs, device=device, dtype=dtype)
            emb = model.get_text_features(**text_inputs).detach().cpu().float().numpy()[0]
            source = f"text:{args.query}"
        elif query_audio_path is not None:
            wave = _process_file_audio(
                query_audio_path,
                target_sr=args.audio_sample_rate,
                seconds=args.audio_seconds,
            )
            audio_inputs = processor(
                audio=[wave],
                sampling_rate=args.audio_sample_rate,
                return_tensors="pt",
                padding=True,
            )
            audio_inputs = _to_device(audio_inputs, device=device, dtype=dtype)
            emb = model.get_audio_features(**audio_inputs).detach().cpu().float().numpy()[0]
            source = f"audio:{query_audio_path}"
        else:
            raise RuntimeError("no query source provided")

    # Normalize dynamic query embedding before cosine retrieval.
    return _normalize_vector(emb), source, None


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for CLAP index search."""
    parser = argparse.ArgumentParser(
        description=(
            "Search a saved CLAP embedding index directly (no index rebuild). "
            "Supports outputs/indexes/audio_index.npz and outputs/genre_split/songs_embed_clap.npz."
        )
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=AUDIO_INDEX_PATH,
        help="Path to saved index .npz containing clap embeddings.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="How many results to return.",
    )
    parser.add_argument(
        "--clap-model-id",
        type=str,
        default=DEFAULT_CLAP_MODEL_ID,
        help="HuggingFace CLAP model id (used for --query / --query-audio).",
    )
    parser.add_argument(
        "--audio-sample-rate",
        type=int,
        default=48_000,
        help="Sample rate used to embed --query-audio.",
    )
    parser.add_argument(
        "--audio-seconds",
        type=float,
        default=10.0,
        help="Clip length in seconds for --query-audio preprocessing.",
    )
    parser.add_argument(
        "--exclude-self",
        action="store_true",
        help="Exclude the seed row when searching via --seed-index or --seed-match.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON_PATH,
        help=(
            "Path to write result payload as JSON. "
            f"Defaults to {DEFAULT_OUTPUT_JSON_PATH}."
        ),
    )
    parser.add_argument(
        "--export-audio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export retrieved system playlist items as WAV files (use --no-export-audio to disable).",
    )
    parser.add_argument(
        "--export-audio-dir",
        type=Path,
        default=DEFAULT_EXPORT_AUDIO_DIR,
        help=f"Audio export root directory. Defaults to {DEFAULT_EXPORT_AUDIO_DIR}.",
    )
    parser.add_argument(
        "--export-target-sr",
        type=int,
        default=44_100,
        help="Target sample rate for exported WAV clips.",
    )
    parser.add_argument(
        "--export-clip-seconds",
        type=float,
        default=30.0,
        help="Max duration in seconds for each exported clip.",
    )
    parser.add_argument(
        "--export-clear-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clear --export-audio-dir before writing clips.",
    )
    parser.add_argument(
        "--musiccaps-audio-dir",
        type=Path,
        default=DEFAULT_MUSICCAPS_AUDIO_DIR,
        help=(
            "MusicCaps cached audio directory used for export when index rows are label-based. "
            f"Defaults to {DEFAULT_MUSICCAPS_AUDIO_DIR}."
        ),
    )
    parser.add_argument(
        "--mert-index-path",
        type=Path,
        default=None,
        help=(
            "Optional standalone MERT index .npz aligned by labels/paths. "
            "Used when --index-path does not include 'mert'."
        ),
    )
    parser.add_argument(
        "--mad-reference-folder",
        type=Path,
        default=USER_HISTORY_FOLDER,
        help=(
            "Reference folder for Set-Level MAD evaluation against retrieved results. "
            f"Defaults to {USER_HISTORY_FOLDER}."
        ),
    )
    parser.add_argument(
        "--user-history-folder",
        type=Path,
        default=USER_HISTORY_FOLDER,
        help=(
            "User history folder used by --history-seed. "
            f"Defaults to {USER_HISTORY_FOLDER}."
        ),
    )
    parser.add_argument(
        "--disliked-reference-folder",
        type=Path,
        default=DISLIKED_REFERENCE_FOLDER,
        help=(
            "Disliked reference folder used by --disliked-seed. "
            f"Defaults to {DISLIKED_REFERENCE_FOLDER}."
        ),
    )

    query_group = parser.add_mutually_exclusive_group(required=True)
    query_group.add_argument("--query", type=str, default=None, help="Text query for CLAP text-audio search.")
    query_group.add_argument(
        "--query-audio",
        type=Path,
        default=None,
        help="Audio file path used as query in CLAP audio-audio search.",
    )
    query_group.add_argument(
        "--seed-index",
        type=int,
        default=None,
        help="Use an existing index row as the query vector (fastest; no model load).",
    )
    query_group.add_argument(
        "--seed-match",
        type=str,
        default=None,
        help="Use the first index row whose label/path contains this text as query vector.",
    )
    query_group.add_argument(
        "--history-seed",
        action="store_true",
        help="Use the first audio file from --user-history-folder as the query clip.",
    )
    query_group.add_argument(
        "--disliked-seed",
        action="store_true",
        help="Use the first audio file from --disliked-reference-folder as the query clip.",
    )
    return parser


def main() -> None:
    """Run CLI search against a saved CLAP embedding index and print ranked results."""
    args = _build_parser().parse_args()

    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")

    index_path = Path(args.index_path)
    if not index_path.exists():
        raise FileNotFoundError(
            f"index file not found: {index_path.resolve()}\n"
            "Build it once first, then run this search script against the saved .npz."
        )

    items, clap_embeddings, metadata, mert_embeddings, item_key = _load_clap_index(index_path=index_path)
    if mert_embeddings is None:
        mert_index_path = (
            Path(args.mert_index_path)
            if args.mert_index_path is not None
            else _find_default_sidecar_mert_index(index_path)
        )
        if mert_index_path is not None and mert_index_path.exists():
            mert_embeddings = _load_aligned_mert_index(index_path=mert_index_path, items=items)

    query_vec, query_source, seed_index = _build_query_vector(
        args=args,
        items=items,
        clap_embeddings=clap_embeddings,
    )
    # With normalized rows/vectors this is cosine similarity for all items.
    scores = clap_embeddings @ query_vec

    if args.exclude_self and seed_index is not None:
        scores[seed_index] = -np.inf

    system_hparams = _active_system_hparams()
    mad_reference_indices, mad_reference_source = _collect_reference_indices(
        items=items,
        reference_folder=Path(args.mad_reference_folder),
        allow_history_meta=(item_key == "labels"),
    )
    disliked_reference_indices, _ = _collect_reference_indices(
        items=items,
        reference_folder=Path(args.disliked_reference_folder),
        allow_history_meta=(item_key == "labels"),
    )

    system_target_count = int(min(int(args.top_k), len(items)))
    top_idx = _select_candidate_indices(
        semantic_scores=scores,
        mert_embeddings=mert_embeddings,
        positive_reference_indices=mad_reference_indices,
        disliked_reference_indices=disliked_reference_indices,
        alpha=float(system_hparams["alpha"]),
        gamma=float(system_hparams["gamma"]),
        lambda_diversity=float(system_hparams["lambda"]),
        candidate_pool_size=int(system_hparams["candidate_pool_size"]),
        entropy_sigma=float(system_hparams["entropy_sigma"]),
        target_candidate_count=system_target_count,
    )
    if len(top_idx) == 0:
        # Hard fallback to semantic top-k if fused selector yields nothing.
        top_idx = _select_top_indices(scores=scores, k=system_target_count)

    results = _build_ranked_results(
        indices=top_idx,
        scores=scores,
        items=items,
        metadata=metadata,
    )

    payload = {
        "index_path": str(index_path.resolve()),
        "query_source": query_source,
        "result_count": len(results),
        "results": results,
        "global_params": {
            "alpha_values": list(ALPHA_VALUES),
            "gamma_values": list(GAMMA_VALUES),
            "lambda_values": list(LAMBDA_VALUES),
            "num_playlists_values": list(NUM_PLAYLISTS_VALUES),
            "playlist_size_values": list(PLAYLIST_SIZE_VALUES),
            "candidate_pool_size_values": list(CANDIDATE_POOL_SIZE_VALUES),
            "entropy_sigma_values": list(ENTROPY_SIGMA_VALUES),
            "pref_norm_mode_values": list(PREF_NORM_MODE_VALUES),
        },
        "system_hparams": {
            "alpha": float(system_hparams["alpha"]),
            "gamma": float(system_hparams["gamma"]),
            "lambda": float(system_hparams["lambda"]),
            "num_playlists": int(system_hparams["num_playlists"]),
            "playlist_size": int(system_hparams["playlist_size"]),
            "candidate_pool_size": int(system_hparams["candidate_pool_size"]),
            "entropy_sigma": float(system_hparams["entropy_sigma"]),
            "pref_norm_mode": str(system_hparams["pref_norm_mode"]),
        },
    }

    print(f"index={index_path} items={len(items)} query={query_source}")
    for item in results:
        genre_suffix = f" genre={item['genre']}" if "genre" in item else ""
        print(
            f"{item['rank']:02d}. [{item['index']}] score={item['score']:.4f}{genre_suffix} "
            f"{item['item']}"
        )

    print(
        "globals: "
        f"alpha={ALPHA_VALUES} gamma={GAMMA_VALUES} lambda={LAMBDA_VALUES} "
        f"num_playlists={NUM_PLAYLISTS_VALUES} playlist_size={PLAYLIST_SIZE_VALUES} "
        f"candidate_pool={CANDIDATE_POOL_SIZE_VALUES} entropy_sigma={ENTROPY_SIGMA_VALUES} "
        f"pref_norm_mode={PREF_NORM_MODE_VALUES}"
    )
    print(
        "system_hparams: "
        f"alpha={float(system_hparams['alpha']):.3f} gamma={float(system_hparams['gamma']):.3f} "
        f"lambda={float(system_hparams['lambda']):.3f} "
        f"num_playlists={int(system_hparams['num_playlists'])} "
        f"playlist_size={int(system_hparams['playlist_size'])} "
        f"candidate_pool={int(system_hparams['candidate_pool_size'])} "
        f"entropy_sigma={float(system_hparams['entropy_sigma']):.3f} "
        f"pref_norm_mode={str(system_hparams['pref_norm_mode'])}"
    )
    baseline_candidate_idx = _select_baseline_candidate_indices(
        semantic_scores=scores,
        mert_embeddings=mert_embeddings,
        positive_reference_indices=mad_reference_indices,
        disliked_reference_indices=disliked_reference_indices,
        target_candidate_count=len(top_idx),
    )
    baseline_results = _build_ranked_results(
        indices=baseline_candidate_idx,
        scores=scores,
        items=items,
        metadata=metadata,
    )
    print(
        "baseline_hparams: "
        f"alpha={BASELINE_ALPHA:.3f} gamma={BASELINE_GAMMA:.3f} lambda={BASELINE_LAMBDA:.3f} "
        f"num_playlists={BASELINE_NUM_PLAYLISTS} playlist_size={BASELINE_PLAYLIST_SIZE} "
        f"candidate_pool={BASELINE_CANDIDATE_POOL_SIZE} "
        f"entropy_sigma={BASELINE_ENTROPY_SIGMA:.3f} "
        f"pref_norm_mode={BASELINE_PREF_NORM_MODE}"
    )

    system_mad_summary: dict[str, float | int] | None = None
    if mert_embeddings is None:
        print(
            "[FALLBACK] Baseline Set-Level MAD: unavailable (no MERT embeddings found in "
            "--index-path or --mert-index-path)"
        )
        print(
            "[FALLBACK] System Set-Level MAD: unavailable (no MERT embeddings found in "
            "--index-path or --mert-index-path)"
        )
    elif not mad_reference_indices:
        print(
            "[FALLBACK] Baseline Set-Level MAD: unavailable "
            f"(no reference tracks from {Path(args.mad_reference_folder)})"
        )
        print(
            "[FALLBACK] System Set-Level MAD: unavailable "
            f"(no reference tracks from {Path(args.mad_reference_folder)})"
        )
    else:
        if len(baseline_candidate_idx) == 0:
            print("[FALLBACK] Baseline Set-Level MAD: unavailable (no baseline candidates selected)")
        else:
            if len(baseline_candidate_idx) != len(top_idx):
                print(
                    "[FALLBACK] Baseline candidate size mismatch: "
                    f"baseline={len(baseline_candidate_idx)} system={len(top_idx)}"
                )
            #print(f"Baseline Set-Level MAD reference source={mad_reference_source}")
            baseline_mad_summary = _compute_set_level_mad(
                candidate_indices=[int(idx) for idx in baseline_candidate_idx.tolist()],
                reference_indices=mad_reference_indices,
                mert_embeddings=mert_embeddings,
            )
            if baseline_mad_summary is None:
                print(
                    "[FALLBACK] Baseline Set-Level MAD: unavailable "
                    "(candidate/reference set empty or mauve missing)"
                )
            else:
                print(
                    "Baseline Set-Level MAD: "
                    f"mauve={float(baseline_mad_summary['mauve']):.4f}, "
                    f"divergence={float(baseline_mad_summary['mauve_divergence']):.4f}, "
                    f"candidates={int(baseline_mad_summary['candidate_count'])}, "
                    f"references={int(baseline_mad_summary['reference_count'])}"
                )

        # print(f"System Set-Level MAD reference source={mad_reference_source}")
        system_mad_summary = _compute_set_level_mad(
            candidate_indices=[int(idx) for idx in top_idx.tolist()],
            reference_indices=mad_reference_indices,
            mert_embeddings=mert_embeddings,
        )
        if system_mad_summary is None:
            print(
                "[FALLBACK] System Set-Level MAD: unavailable "
                "(candidate/reference set empty or mauve missing)"
            )
        else:
            print(
                "System Set-Level MAD: "
                f"mauve={float(system_mad_summary['mauve']):.4f}, "
                f"divergence={float(system_mad_summary['mauve_divergence']):.4f}, "
                f"candidates={int(system_mad_summary['candidate_count'])}, "
                f"references={int(system_mad_summary['reference_count'])}"
            )

    payload["set_level_mad"] = system_mad_summary
    payload["set_level_mad_reference_source"] = mad_reference_source

    if args.export_audio:
        export_data_items, available_count = _build_export_data_items(
            items=items,
            item_key=item_key,
            musiccaps_audio_dir=Path(args.musiccaps_audio_dir),
        )
        if available_count <= 0:
            print(
                "[FALLBACK] Audio export: unavailable "
                f"(no resolvable audio sources for index type '{item_key}')"
            )
            payload["audio_export"] = {
                "enabled": True,
                "exported_playlists": 0,
                "reason": "no_resolvable_audio_sources",
            }
        else:
            out_root = Path(args.export_audio_dir)
            if bool(args.export_clear_existing) and out_root.exists():
                shutil.rmtree(out_root)
            out_root.mkdir(parents=True, exist_ok=True)

            exported_system = _export_search_results_as_audio(
                results=results,
                data_items=export_data_items,
                out_dir=out_root,
                target_sr=int(args.export_target_sr),
                clip_seconds=(
                    float(args.export_clip_seconds)
                    if args.export_clip_seconds is not None and args.export_clip_seconds > 0
                    else None
                ),
                playlist_subdir="system_playlist_01",
                clear_existing=False,
            )
            exported_baseline = _export_search_results_as_audio(
                results=baseline_results,
                data_items=export_data_items,
                out_dir=out_root,
                target_sr=int(args.export_target_sr),
                clip_seconds=(
                    float(args.export_clip_seconds)
                    if args.export_clip_seconds is not None and args.export_clip_seconds > 0
                    else None
                ),
                playlist_subdir="baseline_playlist_01",
                clear_existing=False,
            )
            if not exported_system and not exported_baseline:
                payload["audio_export"] = {
                    "enabled": True,
                    "exported_playlists": 0,
                    "reason": "no_exportable_results",
                }
            else:
                all_exports = exported_system + exported_baseline
                payload["audio_export"] = {
                    "enabled": True,
                    "exported_playlists": int(len(all_exports)),
                    "system_playlists": exported_system,
                    "baseline_playlists": exported_baseline,
                    "playlists": all_exports,
                }
    else:
        payload["audio_export"] = {"enabled": False}

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"saved json: {args.output_json}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"ERROR: {exc}")
