from __future__ import annotations

import io
import json
import sys
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.amp import autocast

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from clap_modules.audio import example_label, process_audio, safe_filename
    from clap_modules.indexing import load_musiccaps_data
    from clap_modules.models import (
        ModelBundle,
        detect_device,
        load_models,
        pool_mert_hidden,
        to_model_device,
    )
    from clap_modules.paths import MUSICCAPS_MERT_INDEX_PATH, USER_HISTORY_MUSICCAPS_DIR
    from clap_modules.progress import tqdm
else:
    from .audio import example_label, process_audio, safe_filename
    from .indexing import load_musiccaps_data
    from .paths import MUSICCAPS_MERT_INDEX_PATH, USER_HISTORY_MUSICCAPS_DIR
    from .models import ModelBundle, detect_device, load_models, pool_mert_hidden, to_model_device
    from .progress import tqdm


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D matrix."""
    # Epsilon keeps zero vectors numerically stable.
    denom = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return (arr / denom).astype(np.float32)


def _example_search_text(example: dict[str, Any], idx: int) -> str:
    """Build one text blob used for keyword matching."""
    keys = [
        "caption",
        "ytid",
        "audioset_positive_labels",
        "audioset_negative_labels",
        "aspect_list",
        "title",
        "track",
        "song",
        "name",
        "genre",
        "id",
        "uid",
        "_local_idx",
    ]
    parts: list[str] = []
    for key in keys:
        if key not in example or example[key] is None:
            continue
        value = example[key]
        if isinstance(value, (str, int, float, bool)):
            parts.append(str(value))
        else:
            try:
                # Preserve structured metadata for keyword matching when serializable.
                parts.append(json.dumps(value, ensure_ascii=False))
            except Exception:
                parts.append(str(value))

    if not parts:
        parts.append(f"item_{idx}")
    return " | ".join(parts)


def _select_seed_index(data: list[dict[str, Any]], keyword_label: str) -> int:
    """Pick first musiccaps row whose metadata text contains the keyword."""
    needle = keyword_label.strip().lower()
    if not needle:
        raise ValueError("keyword_label must be a non-empty string")

    for idx, example in enumerate(data):
        if needle in _example_search_text(example, idx).lower():
            return idx

    raise RuntimeError(f"no musiccaps sample matched keyword label {keyword_label!r}")


def _example_cache_key(example: dict[str, Any], idx: int) -> str:
    """Build a stable cache key for one dataset row."""
    local_idx = example.get("_local_idx", idx)
    ytid = example.get("ytid", "")
    start_s = example.get("start_s", "")
    end_s = example.get("end_s", "")
    caption = example.get("caption", "")
    uid = example.get("uid", example.get("id", ""))
    return f"{local_idx}::{ytid}::{start_s}::{end_s}::{caption}::{uid}"


def _embed_musiccaps_mert(
    data: list[dict[str, Any]],
    models: ModelBundle,
    sample_rate: int = 24_000,
    seconds: int | float | None = 10,
    batch_size: int = 16,
) -> np.ndarray:
    """Embed musiccaps audio rows with MERT only."""
    if not data:
        raise ValueError("data must not be empty")

    mert_dtype = next(models.mert_model.parameters()).dtype
    autocast_device = "cuda" if models.device.type == "cuda" else "cpu"
    all_embs: list[np.ndarray] = []
    total_batches = (len(data) + batch_size - 1) // batch_size

    for start in tqdm(
        range(0, len(data), batch_size),
        total=total_batches,
        desc="Embedding musiccaps (MERT)",
        unit="batch",
    ):
        batch = data[start : start + batch_size]
        waves = [process_audio(example, target_sr=sample_rate, seconds=seconds) for example in batch]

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


def _load_or_build_musiccaps_mert_index(
    data: list[dict[str, Any]],
    models: ModelBundle,
    cache_path: str | Path = MUSICCAPS_MERT_INDEX_PATH,
    sample_rate: int = 24_000,
    seconds: int | float | None = 10,
    batch_size: int = 16,
) -> np.ndarray:
    """Load cached musiccaps MERT vectors or rebuild when cache is stale."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    current_keys = [_example_cache_key(example, idx) for idx, example in enumerate(data)]

    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as stored:
                cached_keys = [str(x) for x in stored["keys"].tolist()]
                cached_mert = np.asarray(stored["mert"], dtype=np.float32)
            # Cache is valid only when row keys still match in both identity and order.
            if cached_keys == current_keys and cached_mert.shape[0] == len(current_keys):
                print(f"Loaded cached musiccaps MERT index: {cache_path}")
                return _normalize_rows(cached_mert)
            print("Cached musiccaps MERT index is stale; rebuilding.")
        except Exception as exc:
            print(f"Failed to read musiccaps MERT cache ({cache_path}): {exc}; rebuilding.")

    mert_embeddings = _embed_musiccaps_mert(
        data=data,
        models=models,
        sample_rate=sample_rate,
        seconds=seconds,
        batch_size=batch_size,
    )
    np.savez_compressed(
        cache_path,
        keys=np.array(current_keys),
        mert=mert_embeddings,
    )
    print(f"Saved musiccaps MERT index: {cache_path}")
    return mert_embeddings


def _decode_example_audio(example: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Decode one dataset row audio payload to mono waveform."""
    field = example.get("audio")
    if field is None:
        field = example.get("file_name")
    if field is None:
        raise KeyError("Expected dataset row to contain `audio` or `file_name` field.")

    if isinstance(field, dict):
        if field.get("bytes") is not None:
            audio, sr = sf.read(io.BytesIO(field["bytes"]), dtype="float32")
        elif field.get("array") is not None and field.get("sampling_rate") is not None:
            audio = np.asarray(field["array"], dtype=np.float32)
            sr = int(field["sampling_rate"])
        elif field.get("path") is not None:
            audio, sr = sf.read(str(field["path"]), dtype="float32")
        else:
            raise ValueError("Unsupported audio payload dict format in dataset row.")
    elif isinstance(field, (str, Path)):
        audio, sr = sf.read(str(field), dtype="float32")
    else:
        raise ValueError(f"Unsupported audio payload type: {type(field)!r}")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, int(sr)


def _export_example_audio(
    example: dict[str, Any],
    out_path: Path,
    target_sr: int = 44_100,
    clip_seconds: int | float | None = 30,
) -> None:
    """Export one musiccaps row to WAV."""
    audio, sr = _decode_example_audio(example)

    if sr != target_sr:
        # Use reduced rational factors for deterministic polyphase resampling.
        common = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // common, sr // common).astype(np.float32)

    if clip_seconds is not None and clip_seconds > 0:
        audio = audio[: int(target_sr * clip_seconds)]

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 1.0:
        # Prevent clipping before writing 16-bit PCM.
        audio = audio / peak

    sf.write(out_path, audio, target_sr, subtype="PCM_16")


def _make_unique_dir(base_dir: Path) -> Path:
    """Create unique dir by suffixing when the base path already exists."""
    if not base_dir.exists():
        base_dir.mkdir(parents=True, exist_ok=False)
        return base_dir

    for i in range(2, 1_000):
        candidate = base_dir.parent / f"{base_dir.name}_{i:02d}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate

    raise RuntimeError(f"failed to create unique output dir for {base_dir}")


def build_musiccaps_history_from_embeddings(
    data: list[dict[str, Any]],
    mert_embeddings: np.ndarray,
    keyword_label: str = "jazz",
    top_k: int = 10,
    dedupe_cosine_threshold: float = 0.9995,
) -> dict[str, Any]:
    """Build music history indices from precomputed MERT embeddings.

    Input:
    - data: loaded musiccaps examples.
    - mert_embeddings: array shape `(N, D)` aligned with `data`.
    - keyword_label: seed keyword to match in metadata text.
    - top_k: number of nearest neighbors to keep (excluding seed).
    - dedupe_cosine_threshold: skip neighbors whose cosine similarity to already
      selected references (seed + accepted neighbors) is >= this threshold.

    Output:
    - dict with `seed_index`, `neighbors`, and `preference_indices` (seed + neighbors).
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if len(data) == 0:
        raise ValueError("data must not be empty")
    if len(data) != len(mert_embeddings):
        raise ValueError("data and mert_embeddings length mismatch")
    if not (-1.0 <= dedupe_cosine_threshold <= 1.0):
        raise ValueError(
            f"dedupe_cosine_threshold must be in [-1, 1], got {dedupe_cosine_threshold}"
        )

    embs = _normalize_rows(np.asarray(mert_embeddings, dtype=np.float32))
    seed_idx = _select_seed_index(data, keyword_label=keyword_label)

    # Unit-norm rows make dot products equal cosine similarity to the seed.
    scores = embs @ embs[seed_idx]
    rank_idx = np.argsort(-scores)
    neighbor_count = min(int(top_k), max(0, len(data) - 1))
    if neighbor_count == 0:
        raise RuntimeError("not enough musiccaps samples to retrieve nearest neighbors")

    neighbors: list[dict[str, Any]] = []
    selected_refs: list[int] = [int(seed_idx)]
    for idx in rank_idx:
        i = int(idx)
        if i == seed_idx:
            continue
        # Skip near-duplicates against seed + already accepted neighbors.
        sim_to_selected = embs[np.asarray(selected_refs, dtype=np.int64)] @ embs[i]
        if float(np.max(sim_to_selected)) >= dedupe_cosine_threshold:
            continue
        neighbors.append(
            {
                "index": i,
                "score": float(scores[i]),
                "label": example_label(data[i], i),
                "search_text": _example_search_text(data[i], i),
            }
        )
        selected_refs.append(i)
        if len(neighbors) >= neighbor_count:
            break

    return {
        "keyword_label": keyword_label,
        "seed_index": int(seed_idx),
        "seed_label": example_label(data[seed_idx], seed_idx),
        "seed_search_text": _example_search_text(data[seed_idx], seed_idx),
        "neighbor_count": len(neighbors),
        "neighbors": neighbors,
        "preference_indices": [int(seed_idx)] + [int(item["index"]) for item in neighbors],
    }


def build_user_history_from_keyword_musiccaps(
    keyword_label: str = "jazz",
    max_items: int = 2_000,
    top_k: int = 10,
    dedupe_cosine_threshold: float = 0.9995,
    output_root: str | Path = USER_HISTORY_MUSICCAPS_DIR,
    mert_cache_path: str | Path = MUSICCAPS_MERT_INDEX_PATH,
    mert_sample_rate: int = 24_000,
    mert_seconds: int | float | None = 10,
    batch_size: int = 16,
    export_sr: int = 44_100,
    export_seconds: int | float | None = 30,
) -> dict[str, Any]:
    """Build user history on musiccaps via MERT nearest-neighbor retrieval.

    Workflow:
    1. Load `musiccaps` rows.
    2. Pick one seed sample whose text metadata contains `keyword_label`.
    3. Compute cosine nearest neighbors in MERT embedding space.
    4. Export seed + nearest neighbors into a dedicated folder.
    """
    data = load_musiccaps_data(max_items=max_items)

    device = detect_device()
    print(f"device={device}")
    models = load_models(device=device)

    mert_embeddings = _load_or_build_musiccaps_mert_index(
        data=data,
        models=models,
        cache_path=mert_cache_path,
        sample_rate=mert_sample_rate,
        seconds=mert_seconds,
        batch_size=batch_size,
    )

    history = build_musiccaps_history_from_embeddings(
        data=data,
        mert_embeddings=mert_embeddings,
        keyword_label=keyword_label,
        top_k=top_k,
        dedupe_cosine_threshold=dedupe_cosine_threshold,
    )
    seed_idx = int(history["seed_index"])
    neighbors = list(history["neighbors"])

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    slug = safe_filename(keyword_label, max_len=48)
    history_dir = _make_unique_dir(output_root / f"user_history_musiccaps_{slug}")

    seed_label = example_label(data[seed_idx], seed_idx)
    seed_file = history_dir / f"00_seed_{safe_filename(seed_label)}_{seed_idx:04d}.wav"
    _export_example_audio(
        data[seed_idx],
        seed_file,
        target_sr=export_sr,
        clip_seconds=export_seconds,
    )

    for rank, item in enumerate(neighbors, start=1):
        idx = int(item["index"])
        label = str(item["label"])
        out_file = history_dir / f"{rank:02d}_{safe_filename(label)}_{idx:04d}.wav"
        _export_example_audio(
            data[idx],
            out_file,
            target_sr=export_sr,
            clip_seconds=export_seconds,
        )
        item["rank"] = rank
        item["export_path"] = str(out_file)

    meta = {
        "max_items": int(max_items),
        "keyword_label": history["keyword_label"],
        "dedupe_cosine_threshold": float(dedupe_cosine_threshold),
        "seed_index": int(seed_idx),
        "seed_label": seed_label,
        "seed_search_text": history["seed_search_text"],
        "seed_export_path": str(seed_file),
        "history_dir": str(history_dir.resolve()),
        "mert_cache_path": str(Path(mert_cache_path).resolve()),
        "neighbor_count": int(history["neighbor_count"]),
        "preference_indices": history["preference_indices"],
        "neighbors": neighbors,
    }
    meta_path = history_dir / "history_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"seed index: {seed_idx}")
    print(f"history folder: {history_dir}")
    print(f"metadata: {meta_path}")
    return meta


def main() -> None:
    """Entrypoint with hardcoded keyword."""
    hardcoded_keyword_label = "jazz"
    result = build_user_history_from_keyword_musiccaps(keyword_label=hardcoded_keyword_label)
    print(f"Copied {result['neighbor_count']} nearest musiccaps audio files")


if __name__ == "__main__":
    main()
