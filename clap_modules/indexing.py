from __future__ import annotations

import csv
import json
import random
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from torch.amp import autocast
from torch.utils.data import DataLoader

from .audio import collate_decode, decode_example_audio, process_file_audio, safe_filename
from .models import ModelBundle, pool_mert_hidden, to_model_device
from .paths import AUDIO_INDEX_PATH, GENRE_SPLIT_DIR, MUSICCAPS_CACHE_DIR, SONGS_DIR
from .progress import tqdm

MUSICCAPS_DATASET_ID = "CLAPv2/MusicCaps"
MUSICCAPS_DATASET_URL = "https://huggingface.co/datasets/CLAPv2/MusicCaps"
MUSICCAPS_CACHE_INDEX_FILE = "rows.jsonl"
MUSICCAPS_CACHE_META_FILE = "meta.json"
MUSICCAPS_AUDIO_COLUMNS = ("audio", "file_name", "file", "path")


def _json_compatible(value: Any) -> Any:
    """Convert values into JSON-safe primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return None
    if isinstance(value, dict):
        return {str(k): _json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_compatible(v) for v in value]
    return str(value)


def _load_musiccaps_cache(cache_dir: Path, max_items: int) -> list[dict[str, Any]] | None:
    """Load cached rows when a valid cache is present."""
    rows_path = cache_dir / MUSICCAPS_CACHE_INDEX_FILE
    meta_path = cache_dir / MUSICCAPS_CACHE_META_FILE
    if not rows_path.exists() or not meta_path.exists():
        return None

    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return None

    if str(meta.get("dataset_id")) != MUSICCAPS_DATASET_ID:
        return None

    data: list[dict[str, Any]] = []
    try:
        with rows_path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_items:
                    break
                row = json.loads(line)
                audio_payload = row.get("audio")
                path_value: str | None
                if isinstance(audio_payload, dict):
                    path_value = str(audio_payload.get("path", ""))
                elif isinstance(audio_payload, str):
                    path_value = audio_payload
                else:
                    return None

                if not path_value:
                    return None
                audio_path = Path(path_value)
                if not audio_path.exists():
                    return None

                row["audio"] = {"path": str(audio_path.resolve())}
                row["_local_idx"] = int(row.get("_local_idx", i))
                data.append(row)
    except Exception:
        return None

    if len(data) < max_items:
        # Treat partial caches as stale to keep deterministic subset size.
        return None
    return data


def _cache_audio_filename(example: dict[str, Any], idx: int) -> str:
    """Build deterministic filename for one cached dataset row."""
    ytid = example.get("ytid") or example.get("id") or example.get("uid") or f"item_{idx}"
    start_s = example.get("start_s")
    end_s = example.get("end_s")
    token = f"{ytid}"
    if start_s is not None or end_s is not None:
        token = f"{token}_{start_s}_{end_s}"
    return f"{idx:05d}_{safe_filename(token)}.wav"


def _cache_musiccaps_row(example: dict[str, Any], idx: int, audio_path: Path) -> dict[str, Any]:
    """Build one cache/runtime row with local audio path and JSON-safe metadata."""
    row: dict[str, Any] = {}
    for key, value in example.items():
        if key in MUSICCAPS_AUDIO_COLUMNS:
            continue
        row[key] = _json_compatible(value)
    row["_local_idx"] = idx
    row["audio"] = {"path": str(audio_path.resolve())}
    return row


def _write_musiccaps_cache(
    cache_dir: Path,
    rows: list[dict[str, Any]],
    audio_column: str,
) -> None:
    """Persist metadata rows and cache manifest."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows_path = cache_dir / MUSICCAPS_CACHE_INDEX_FILE
    meta_path = cache_dir / MUSICCAPS_CACHE_META_FILE

    with rows_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")

    meta = {
        "dataset_id": MUSICCAPS_DATASET_ID,
        "dataset_url": MUSICCAPS_DATASET_URL,
        "count": len(rows),
        "audio_column": audio_column,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_musiccaps_data(
    max_items: int = 2_000,
    cache_dir: str | Path = MUSICCAPS_CACHE_DIR,
    use_cache: bool = True,
    refresh_cache: bool = False,
) -> list[dict[str, Any]]:
    """Load a bounded subset of MusicCaps with optional persistent local audio caching.

    Input:
    - max_items: max number of examples to collect from `train` split.
    - cache_dir: directory used for local audio + metadata cache.
    - use_cache: load/store local cache when True.
    - refresh_cache: force a rebuild of cache data from source when True.

    Output:
    - list of dict rows length `N <= max_items`; rows contain metadata and local audio paths.
    """
    if max_items <= 0:
        raise ValueError("max_items must be positive")

    cache_dir = Path(cache_dir)
    audio_cache_dir = cache_dir / "audio"

    if use_cache and not refresh_cache:
        cached = _load_musiccaps_cache(cache_dir=cache_dir, max_items=max_items)
        if cached is not None:
            print(f"loaded {len(cached)} examples from musiccaps cache ({cache_dir})")
            return cached

    ds = load_dataset(MUSICCAPS_DATASET_ID, streaming=True)
    split = ds["train"]
    audio_column: str | None = None
    for candidate in MUSICCAPS_AUDIO_COLUMNS:
        if candidate in split.column_names:
            audio_column = candidate
            break

    if audio_column is None:
        raise RuntimeError(
            f"{MUSICCAPS_DATASET_ID} has no bundled audio column. "
            "Inspect the dataset card and provide an audio field. "
            f"Source: {MUSICCAPS_DATASET_URL}"
        )

    # Keep raw payload handles and decode explicitly during preprocessing/export.
    ds = ds.cast_column(audio_column, Audio(decode=False))

    data: list[dict[str, Any]] = []
    cached_rows: list[dict[str, Any]] = []
    if use_cache:
        audio_cache_dir.mkdir(parents=True, exist_ok=True)
    for i, example in enumerate(
        tqdm(
            islice(ds["train"], max_items),
            total=max_items,
            desc="Loading musiccaps",
            unit="item",
        )
    ):
        example["_local_idx"] = i
        if audio_column != "audio":
            example["audio"] = example[audio_column]

        if use_cache:
            cached_audio_path = audio_cache_dir / _cache_audio_filename(example, i)
            if refresh_cache or not cached_audio_path.exists():
                audio, sr = decode_example_audio(example)
                # Materialize local WAV once so downstream runs avoid repeated remote decode.
                sf.write(cached_audio_path, audio, sr, subtype="PCM_16")
            row = _cache_musiccaps_row(example, i, cached_audio_path)
            cached_rows.append(row)
            data.append(row)
        else:
            data.append(example)

    print(f"loaded {len(data)} examples from musiccaps")
    if not data:
        raise RuntimeError("No examples loaded from musiccaps")

    if use_cache:
        _write_musiccaps_cache(
            cache_dir=cache_dir,
            rows=cached_rows,
            audio_column=audio_column,
        )
        print(f"cached {len(cached_rows)} examples to {cache_dir}")
    return data


def build_loader(
    data: list[dict[str, Any]],
    batch_size: int = 16,
    clap_sr: int = 48_000,
    mert_sr: int = 24_000,
    seconds: int | float | None = 10,
) -> DataLoader:
    """Create a torch DataLoader that decodes audio into CLAP/MERT-ready batches.

    Input:
    - data: list of dataset rows.
    - batch_size: number of items per batch.
    - clap_sr/mert_sr: sample rates used by collate decode function.
    - seconds: optional fixed duration for each decoded waveform.

    Output:
    - DataLoader yielding dict batches with:
      - `labels`: list[str] length `B`,
      - `clap_audios`: list[np.ndarray] each `(N_clap,)`,
      - `mert_audios`: list[np.ndarray] each `(N_mert,)`.
    """
    collate = partial(
        collate_decode,
        clap_sr=clap_sr,
        mert_sr=mert_sr,
        seconds=seconds,
    )
    return DataLoader(
        data,
        batch_size=batch_size,
        collate_fn=collate,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def embed_musiccaps(
    data: list[dict[str, Any]],
    models: ModelBundle,
    batch_size: int = 16,
    clap_sr: int = 48_000,
    mert_sr: int = 24_000,
    seconds: int | float | None = 10,
    save_path: str | Path | None = AUDIO_INDEX_PATH,
) -> dict[str, Any]:
    """Build normalized CLAP and MERT embedding matrices for dataset items.

    Input:
    - data: list of dataset rows of length `N`.
    - models: loaded `ModelBundle`.
    - batch_size/clap_sr/mert_sr/seconds: audio decode + model inference parameters.
    - save_path: optional `.npz` path to persist labels and embeddings.

    Output:
    - dict with:
      - `labels`: list[str] length `N`,
      - `clap_embeddings`: float32 array shape `(N, D_clap)`,
      - `mert_embeddings`: float32 array shape `(N, D_mert)`.
    """
    loader = build_loader(
        data=data,
        batch_size=batch_size,
        clap_sr=clap_sr,
        mert_sr=mert_sr,
        seconds=seconds,
    )

    all_labels: list[str] = []
    all_clap: list[np.ndarray] = []
    all_mert: list[np.ndarray] = []

    clap_dtype = next(models.clap_model.parameters()).dtype
    mert_dtype = next(models.mert_model.parameters()).dtype
    autocast_device = "cuda" if models.device.type == "cuda" else "cpu"

    for batch in tqdm(
        loader,
        total=len(loader),
        desc="Embedding musiccaps (CLAP+MERT)",
        unit="batch",
    ):
        with torch.no_grad():
            clap_inputs = models.clap_processor(
                audio=batch["clap_audios"],
                sampling_rate=clap_sr,
                return_tensors="pt",
                padding=True,
            )
            clap_inputs = to_model_device(clap_inputs, models.device, clap_dtype)
            clap_emb = models.clap_model.get_audio_features(**clap_inputs)

            mert_inputs = models.mert_feature_extractor(
                batch["mert_audios"],
                sampling_rate=mert_sr,
                return_tensors="pt",
                padding=True,
            )
            mert_inputs = to_model_device(mert_inputs, models.device, mert_dtype)
            with autocast(
                device_type=autocast_device,
                enabled=(models.device.type == "cuda"),
            ):
                mert_out = models.mert_model(**mert_inputs)
            hidden = mert_out.last_hidden_state
            mask = mert_inputs.get("attention_mask")
            mert_emb = pool_mert_hidden(hidden, mask, models.mert_model)

        all_labels.extend(batch["labels"])
        all_clap.append(clap_emb.detach().cpu().float().numpy())
        all_mert.append(mert_emb.detach().cpu().float().numpy())

    clap_embeddings = np.concatenate(all_clap, axis=0)
    mert_embeddings = np.concatenate(all_mert, axis=0)

    # Normalize once so retrieval can use fast cosine via dot product.
    clap_embeddings /= np.linalg.norm(clap_embeddings, axis=1, keepdims=True) + 1e-12
    mert_embeddings /= np.linalg.norm(mert_embeddings, axis=1, keepdims=True) + 1e-12

    if save_path is not None:
        np.savez_compressed(
            str(save_path),
            labels=np.array(all_labels),
            clap=clap_embeddings,
            mert=mert_embeddings,
        )
        print(f"saved index with {len(all_labels)} files to {save_path}")

    return {
        "labels": all_labels,
        "clap_embeddings": clap_embeddings.astype(np.float32),
        "mert_embeddings": mert_embeddings.astype(np.float32),
    }


def split_songs_and_build_clap_index(
    models: ModelBundle,
    songs_root: str | Path = SONGS_DIR,
    out_dir: str | Path = GENRE_SPLIT_DIR,
    embed_ratio: float = 0.8,
    train_ratio: float = 0.1,
    test_ratio: float = 0.1,
    split_seed: int = 42,
    clap_sample_rate: int = 48_000,
    mert_sample_rate: int = 24_000,
    max_seconds: int | float | None = 10,
    batch_size: int = 16,
    supported_audio_exts: set[str] | None = None,
) -> dict[str, Any]:
    """Split local songs and build strictly aligned CLAP + MERT indices.

    Input:
    - models: loaded `ModelBundle`.
    - songs_root: root directory containing per-genre subfolders.
    - out_dir: output directory for CSV, NPZ, and metadata JSON.
    - embed_ratio/train_ratio/test_ratio: per-genre split fractions summing to 1.0.
    - split_seed: deterministic shuffle seed.
    - clap_sample_rate/mert_sample_rate/max_seconds/batch_size:
      audio preprocessing and embedding params.
    - supported_audio_exts: allowed file extensions (defaults to common audio formats).

    Output:
    - dict with paths and in-memory split/embed artifacts:
      - `split_csv`, `embed_clap_npz`, `embed_mert_npz`, `meta_json`: `Path`,
      - `genre_summary`: list[dict] with per-genre counts,
      - `split_rows`: list[dict] with fields `path/genre/split`,
      - `embed_paths`: list[str] length `N_embed`,
      - `embed_song_ids`: list[str] length `N_embed`,
      - `embed_genres`: list[str] length `N_embed`,
      - `embed_clap`: float32 array shape `(N_embed, D_clap)`.
      - `embed_mert`: float32 array shape `(N_embed, D_mert)`.
    """
    songs_root = Path(songs_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = supported_audio_exts or {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}

    ratio_sum = embed_ratio + train_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {ratio_sum}")

    genre_dirs = sorted([d for d in songs_root.iterdir() if d.is_dir()])
    if not genre_dirs:
        raise RuntimeError(f"No genre folders found under {songs_root.resolve()}")

    split_rows: list[dict[str, Any]] = []
    genre_summary: list[dict[str, Any]] = []

    for genre_dir in genre_dirs:
        files = sorted([p for p in genre_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])
        if not files:
            continue

        # Per-genre seeded RNG keeps splits reproducible while varying by genre.
        rng = random.Random(f"{split_seed}:{genre_dir.name}")
        rng.shuffle(files)

        n = len(files)
        # Integer truncation is intentional; remainder is assigned to the test split.
        n_embed = int(n * embed_ratio)
        n_train = int(n * train_ratio)
        n_test = n - n_embed - n_train

        embed_files = files[:n_embed]
        train_files = files[n_embed : n_embed + n_train]
        test_files = files[n_embed + n_train :]

        for path in embed_files:
            split_rows.append({"path": str(path), "genre": genre_dir.name, "split": "embed"})
        for path in train_files:
            split_rows.append({"path": str(path), "genre": genre_dir.name, "split": "train"})
        for path in test_files:
            split_rows.append({"path": str(path), "genre": genre_dir.name, "split": "test"})

        genre_summary.append(
            {
                "genre": genre_dir.name,
                "total": n,
                "embed": n_embed,
                "train": n_train,
                "test": n_test,
            }
        )

    split_csv = out_dir / "songs_genre_splits.csv"
    with split_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "genre", "split"])
        writer.writeheader()
        writer.writerows(split_rows)

    embed_rows = [row for row in split_rows if row["split"] == "embed"]
    if not embed_rows:
        raise RuntimeError("No files in embed split.")

    all_embed_paths: list[str] = []
    all_embed_song_ids: list[str] = []
    all_embed_genres: list[str] = []
    all_embed_clap_vectors: list[np.ndarray] = []
    all_embed_mert_vectors: list[np.ndarray] = []

    clap_dtype = next(models.clap_model.parameters()).dtype
    mert_dtype = next(models.mert_model.parameters()).dtype
    autocast_device = "cuda" if models.device.type == "cuda" else "cpu"
    total_batches = (len(embed_rows) + batch_size - 1) // batch_size

    def to_song_id(path_str: str) -> str:
        """Map an absolute song path to a stable songs-root-relative identifier."""
        path = Path(path_str)
        try:
            return path.resolve().relative_to(songs_root.resolve()).as_posix()
        except Exception:
            return path.resolve().as_posix()

    for start in tqdm(
        range(0, len(embed_rows), batch_size),
        total=total_batches,
        desc="Embedding local songs (CLAP+MERT aligned)",
        unit="batch",
    ):
        batch = embed_rows[start : start + batch_size]
        clap_waves: list[np.ndarray] = []
        mert_waves: list[np.ndarray] = []
        kept: list[dict[str, Any]] = []

        for row in batch:
            try:
                clap_wave = process_file_audio(
                    row["path"],
                    target_sr=clap_sample_rate,
                    seconds=max_seconds,
                )
                mert_wave = process_file_audio(
                    row["path"],
                    target_sr=mert_sample_rate,
                    seconds=max_seconds,
                )
                clap_waves.append(clap_wave)
                mert_waves.append(mert_wave)
                kept.append(row)
            except Exception as exc:
                print(f"[WARN] Skipping {row['path']}: {exc}")

        if not kept:
            continue

        with torch.no_grad():
            clap_inputs = models.clap_processor(
                audio=clap_waves,
                sampling_rate=clap_sample_rate,
                return_tensors="pt",
                padding=True,
            )
            clap_inputs = to_model_device(clap_inputs, models.device, clap_dtype)
            clap_emb = (
                models.clap_model.get_audio_features(**clap_inputs).detach().cpu().float().numpy()
            )

            mert_inputs = models.mert_feature_extractor(
                mert_waves,
                sampling_rate=mert_sample_rate,
                return_tensors="pt",
                padding=True,
            )
            mert_inputs = to_model_device(mert_inputs, models.device, mert_dtype)
            with autocast(
                device_type=autocast_device,
                enabled=(models.device.type == "cuda"),
            ):
                mert_out = models.mert_model(**mert_inputs)
            hidden = mert_out.last_hidden_state
            mask = mert_inputs.get("attention_mask")
            mert_emb = pool_mert_hidden(hidden, mask, models.mert_model).detach().cpu().float().numpy()

        all_embed_clap_vectors.append(clap_emb)
        all_embed_mert_vectors.append(mert_emb)
        # Append metadata in the same order as embeddings to preserve strict row alignment.
        for row in kept:
            path_str = str(row["path"])
            all_embed_paths.append(path_str)
            all_embed_song_ids.append(to_song_id(path_str))
            all_embed_genres.append(str(row["genre"]))

    if not all_embed_clap_vectors or not all_embed_mert_vectors:
        raise RuntimeError("No embed files were embedded successfully for aligned CLAP/MERT indices.")

    if len(all_embed_clap_vectors) != len(all_embed_mert_vectors):
        raise RuntimeError("internal alignment error: CLAP/MERT batch counts differ")

    embed_clap = np.concatenate(all_embed_clap_vectors, axis=0)
    embed_mert = np.concatenate(all_embed_mert_vectors, axis=0)
    # Final cosine-ready normalization for both towers.
    embed_clap /= np.linalg.norm(embed_clap, axis=1, keepdims=True) + 1e-12
    embed_mert /= np.linalg.norm(embed_mert, axis=1, keepdims=True) + 1e-12

    if not (embed_clap.shape[0] == embed_mert.shape[0] == len(all_embed_paths)):
        raise RuntimeError(
            "strict alignment failed: "
            f"clap_rows={embed_clap.shape[0]}, "
            f"mert_rows={embed_mert.shape[0]}, "
            f"path_rows={len(all_embed_paths)}"
        )

    paths_arr = np.array(all_embed_paths)
    song_ids_arr = np.array(all_embed_song_ids)
    genres_arr = np.array(all_embed_genres)

    embed_clap_npz = out_dir / "songs_embed_clap.npz"
    embed_mert_npz = out_dir / "songs_embed_mert.npz"
    np.savez_compressed(
        embed_clap_npz,
        paths=paths_arr,
        song_ids=song_ids_arr,
        genres=genres_arr,
        clap=embed_clap,
    )
    np.savez_compressed(
        embed_mert_npz,
        paths=paths_arr,
        song_ids=song_ids_arr,
        genres=genres_arr,
        mert=embed_mert,
    )

    meta_json = out_dir / "songs_embed_clap_meta.json"
    meta_json.write_text(
        json.dumps(
            {
                "songs_root": str(songs_root.resolve()),
                "split_seed": split_seed,
                "embed_ratio": embed_ratio,
                "train_ratio": train_ratio,
                "test_ratio": test_ratio,
                "clap_sample_rate": clap_sample_rate,
                "mert_sample_rate": mert_sample_rate,
                "max_seconds": max_seconds,
                "embed_count": len(all_embed_paths),
                "split_count": len(split_rows),
                "embed_clap_npz": str(embed_clap_npz.resolve()),
                "embed_mert_npz": str(embed_mert_npz.resolve()),
                "alignment": {
                    "row_count": int(embed_clap.shape[0]),
                    "paths_match": True,
                    "song_ids_match": True,
                },
                "genres": genre_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Saved split labels:", split_csv)
    print("Saved aligned CLAP index:", embed_clap_npz)
    print("Saved aligned MERT index:", embed_mert_npz)
    print("Saved metadata:", meta_json)

    return {
        "split_csv": split_csv,
        "embed_npz": embed_clap_npz,
        "embed_clap_npz": embed_clap_npz,
        "embed_mert_npz": embed_mert_npz,
        "meta_json": meta_json,
        "genre_summary": genre_summary,
        "split_rows": split_rows,
        "embed_paths": all_embed_paths,
        "embed_song_ids": all_embed_song_ids,
        "embed_genres": all_embed_genres,
        "embed_clap": embed_clap.astype(np.float32),
        "embed_mert": embed_mert.astype(np.float32),
    }
