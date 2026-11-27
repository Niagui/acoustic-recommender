from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from clap_modules.export import export_playlists
from clap_modules.indexing import (
    embed_musiccaps,
    load_musiccaps_data,
    split_songs_and_build_clap_index,
)
from clap_modules.models import detect_device, load_models
from clap_modules.paths import (
    AUDIO_INDEX_PATH,
    DISLIKED_REFERENCE_FOLDER,
    GENRE_SPLIT_DIR,
    PLAYLISTS_DIR,
    POSITIVE_CENTROID_JSON,
    SONGS_DIR,
    USER_HISTORY_FOLDER,
)
from clap_modules.retrieval import PlaylistEngine
from clap_modules.user_history_musiccaps import build_musiccaps_history_from_embeddings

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


def _load_history_audio_paths(history_folder: str | Path) -> list[str]:
    """Load sorted audio file paths from a history folder."""
    folder = Path(history_folder)
    if not folder.exists() or not folder.is_dir():
        return []
    files = [
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    files.sort(key=lambda p: str(p))
    unique_files: list[Path] = []
    seen_paths: set[str] = set()
    for path in files:
        try:
            key = str(path.resolve())
        except Exception:
            key = str(path.absolute())
        if key in seen_paths:
            continue
        seen_paths.add(key)
        unique_files.append(path)
    return [str(path) for path in unique_files]


PIPELINE_CONFIG: dict[str, Any] = {
    # A/B control for preference normalization variants.
    "ab_eval": {
        "run": False,
        "random_seed": 42,
        "default_pref_norm_mode": "independent_minmax_then_contrastive",
        "candidate_pref_norm_mode": "independent_minmax_then_contrastive",
        "pref_norm_modes": [
            "independent_minmax_then_contrastive",
        ],
    },
    # MusicCaps indexing inputs used to build CLAP+MERT retrieval space.
    "musiccaps": {
        "max_items": 2_000,
        "batch_size": 16,
        "clap_sample_rate": 48_000,
        "mert_sample_rate": 24_000,
        "seconds": 10,
        "save_path": str(AUDIO_INDEX_PATH),
    },
    # Local song split/index config.
    "song_index": {
        "songs_root": str(SONGS_DIR),
        "out_dir": str(GENRE_SPLIT_DIR),
        "embed_ratio": 0.8,
        "train_ratio": 0.1,
        "test_ratio": 0.1,
        "split_seed": 42,
        "clap_sample_rate": 48_000,
        "max_seconds": 10,
        "batch_size": 16,
    },
    # User preference history sampling.
    "history": {
        "keyword_label": "jazz",
        "top_k": 10,
        "history_folder": str(USER_HISTORY_FOLDER),
        "prefer_history_folder": True,
    },
    # Disliked reference sampling for contrastive preference penalty.
    "disliked": {
        "folder": str(DISLIKED_REFERENCE_FOLDER),
        "prefer_disliked_folder": True,
    },
    # Playlist engine behavior.
    "engine": {
        "max_seconds": 10,
        "positive_centroid_json": str(POSITIVE_CENTROID_JSON),
    },
    # Retrieval/search tunables (centralized for easy tuning).
    "query": {
        "keyword": "jazz",
        "num_playlists": 3,
        "playlist_size": 5,
        "candidate_pool_size": 120,
        "alpha": 0.7,
        "gamma": None,
        "diversity_weight": 0.15,
        "entropy_sigma": 0.01,
    },
    # Audio export knobs.
    "export": {
        "out_dir": str(PLAYLISTS_DIR),
        "target_sr": 44_100,
        "clip_seconds": 30,
        "clear_existing": True,
    },
}


def main() -> None:
    """Run the end-to-end pipeline: embed, split/index, retrieve, and export playlists.

    Input:
    - none (configuration is read from `PIPELINE_CONFIG` in this file).

    Output:
    - returns `None`; side effects include model inference, files written to disk, and console logs.
    """
    ab_cfg = PIPELINE_CONFIG["ab_eval"]
    musiccaps_cfg = PIPELINE_CONFIG["musiccaps"]
    song_index_cfg = PIPELINE_CONFIG["song_index"]
    history_cfg = PIPELINE_CONFIG["history"]
    disliked_cfg = PIPELINE_CONFIG["disliked"]
    engine_cfg = PIPELINE_CONFIG["engine"]
    query_cfg = PIPELINE_CONFIG["query"]
    export_cfg = PIPELINE_CONFIG["export"]

    PREF_NORM_MODE = str(ab_cfg["default_pref_norm_mode"])
    RUN_PREF_NORM_AB = bool(ab_cfg["run"])
    AB_RANDOM_SEED = int(ab_cfg["random_seed"])

    pref_norm_modes = [str(mode) for mode in ab_cfg.get("pref_norm_modes", [])]
    if PREF_NORM_MODE not in pref_norm_modes:
        pref_norm_modes.insert(0, PREF_NORM_MODE)

    device = detect_device()
    print(f"numpy={np.__version__}")
    print(f"torch={torch.__version__}")
    print(f"device={device}")

    models = load_models(device=device)

    data = load_musiccaps_data(max_items=int(musiccaps_cfg["max_items"]))
    # Build the shared embedding index used by retrieval and preference scoring.
    index = embed_musiccaps(
        data=data,
        models=models,
        batch_size=int(musiccaps_cfg["batch_size"]),
        clap_sr=int(musiccaps_cfg["clap_sample_rate"]),
        mert_sr=int(musiccaps_cfg["mert_sample_rate"]),
        seconds=float(musiccaps_cfg["seconds"]),
        save_path=str(musiccaps_cfg["save_path"]),
    )

    split_info = split_songs_and_build_clap_index(
        models=models,
        songs_root=Path(str(song_index_cfg["songs_root"])),
        out_dir=Path(str(song_index_cfg["out_dir"])),
        embed_ratio=float(song_index_cfg["embed_ratio"]),
        train_ratio=float(song_index_cfg["train_ratio"]),
        test_ratio=float(song_index_cfg["test_ratio"]),
        split_seed=int(song_index_cfg["split_seed"]),
        clap_sample_rate=int(song_index_cfg["clap_sample_rate"]),
        max_seconds=float(song_index_cfg["max_seconds"]),
        batch_size=int(song_index_cfg["batch_size"]),
    )
    print("Per-genre counts:")
    for row in split_info["genre_summary"]:
        print(
            f"- {row['genre']}: total={row['total']}, "
            f"embed={row['embed']}, train={row['train']}, test={row['test']}"
        )

    history_library: list[Any] = []
    prefer_history_folder = bool(history_cfg.get("prefer_history_folder", True))
    history_folder = history_cfg.get("history_folder")
    if prefer_history_folder and history_folder:
        history_library = _load_history_audio_paths(history_folder)
        if history_library:
            print(
                f"user history folder={Path(str(history_folder)).resolve()} "
                f"refs={len(history_library)}"
            )
        else:
            print(
                "[FALLBACK] history folder: "
                "no audio files found; using musiccaps neighbor history"
            )

    if not history_library:
        # Build a musiccaps-based user history from MERT neighbors to drive preference reranking.
        history = build_musiccaps_history_from_embeddings(
            data=data,
            mert_embeddings=index["mert_embeddings"],
            keyword_label=str(history_cfg["keyword_label"]),
            top_k=int(history_cfg["top_k"]),
        )
        history_library = history["preference_indices"]
        print(
            f"user history seed=[{history['seed_index']}] {history['seed_label']} "
            f"refs={len(history_library)}"
        )

    disliked_library: list[str] = []
    prefer_disliked_folder = bool(disliked_cfg.get("prefer_disliked_folder", True))
    disliked_folder = disliked_cfg.get("folder")
    if prefer_disliked_folder and disliked_folder:
        disliked_library = _load_history_audio_paths(disliked_folder)
        if disliked_library:
            print(
                f"disliked reference folder={Path(str(disliked_folder)).resolve()} "
                f"refs={len(disliked_library)}"
            )
        else:
            print(
                "[FALLBACK] disliked folder: "
                "no audio files found; running without disliked references"
            )

    engine = PlaylistEngine(
        models=models,
        labels=index["labels"],
        clap_embeddings=index["clap_embeddings"],
        mert_embeddings=index["mert_embeddings"],
        user_preference_library=history_library,
        max_seconds=float(engine_cfg["max_seconds"]),
    )
    centroid_out = engine_cfg.get("positive_centroid_json")
    if centroid_out:
        centroid_path = engine.save_positive_centroid_json(out_path=str(centroid_out))
        print(f"saved positive centroid baseline: {centroid_path}")

    query_kwargs = {
        "keyword": str(query_cfg["keyword"]),
        "num_playlists": int(query_cfg["num_playlists"]),
        "playlist_size": int(query_cfg["playlist_size"]),
        "candidate_pool_size": int(query_cfg["candidate_pool_size"]),
        "alpha": float(query_cfg["alpha"]),
        "gamma": query_cfg.get("gamma"),
        "disliked_library": disliked_library,
        "diversity_weight": float(query_cfg["diversity_weight"]),
        "entropy_sigma": float(query_cfg["entropy_sigma"]),
    }

    ab_playlists: dict[str, list[dict[str, object]]] = {}
    if RUN_PREF_NORM_AB:
        baseline_mode = str(ab_cfg["default_pref_norm_mode"])
        candidate_mode = str(ab_cfg["candidate_pref_norm_mode"])
        if baseline_mode not in pref_norm_modes or candidate_mode not in pref_norm_modes:
            raise ValueError(
                "ab_eval baseline/candidate modes must both be present in ab_eval.pref_norm_modes"
            )

        ab_results: dict[str, dict[str, float]] = {}
        for mode in pref_norm_modes:
            # Reset RNG so each mode comparison uses identical exploration noise.
            np.random.seed(AB_RANDOM_SEED)
            mode_playlists = engine.query_best_playlists(
                **query_kwargs,
                pref_norm_mode=mode,
            )
            ab_playlists[mode] = mode_playlists
            mode_scores = [float(p["playlist_score"]) for p in mode_playlists]
            mode_div_pen = [float(p["diversity_penalty"]) for p in mode_playlists]
            mode_indices = [
                int(item["index"])
                for playlist in mode_playlists
                for item in playlist.get("items", [])
            ]
            mode_mauve = engine.compute_set_mauve_divergence(
                candidate_indices=mode_indices,
                reference_library=history_library,
            )
            if mode_mauve is None:
                print(
                    "[FALLBACK] A/B normalization eval: "
                    f"MAUVE divergence unavailable for mode={mode}; using +inf sentinel"
                )
            ab_results[mode] = {
                "playlist_score_mean": float(np.mean(mode_scores)) if mode_scores else float("-inf"),
                "diversity_penalty_mean": float(np.mean(mode_div_pen)) if mode_div_pen else float("inf"),
                "mauve_divergence": (
                    float(mode_mauve["mauve_divergence"])
                    if mode_mauve is not None
                    else float("inf")
                ),
            }

        print("Preference normalization A/B summary:")
        for mode, summary in ab_results.items():
            print(
                f"- {mode}: "
                f"score_mean={summary['playlist_score_mean']:.4f}, "
                f"div_pen_mean={summary['diversity_penalty_mean']:.4f}, "
                f"mauve_div={summary['mauve_divergence']:.4f}"
            )

        baseline = ab_results[baseline_mode]
        candidate = ab_results[candidate_mode]
        # Candidate must dominate baseline on all tracked metrics to be adopted.
        candidate_is_better = (
            candidate["playlist_score_mean"] >= baseline["playlist_score_mean"]
            and candidate["diversity_penalty_mean"] <= baseline["diversity_penalty_mean"]
            and candidate["mauve_divergence"] <= baseline["mauve_divergence"]
        )
        PREF_NORM_MODE = (
            candidate_mode
            if candidate_is_better
            else baseline_mode
        )
        if not candidate_is_better:
            print(
                "[FALLBACK] A/B normalization eval: "
                "candidate mode did not dominate baseline; keeping baseline mode"
            )
    else:
        print(
            "[FALLBACK] A/B normalization eval: "
            "RUN_PREF_NORM_AB is disabled; using configured default mode without comparison"
        )

    np.random.seed(AB_RANDOM_SEED)
    cached_playlists = ab_playlists.get(PREF_NORM_MODE)
    if cached_playlists is None:
        print(
            "[FALLBACK] playlist generation: "
            "selected mode playlists not cached from A/B run; recomputing directly"
        )
    # Reuse cached A/B run outputs when available to avoid extra stochastic reruns.
    playlists = cached_playlists or engine.query_best_playlists(
        **query_kwargs,
        pref_norm_mode=PREF_NORM_MODE,
    )
    print(f"preference normalization mode={PREF_NORM_MODE}")

    for p_rank, playlist in enumerate(playlists, start=1):
        print(
            f"Playlist {p_rank}: "
            f"score={playlist['playlist_score']:.4f}, "
            f"retrieval={playlist['retrieval_score']:.4f}, "
            f"pref={playlist['preference_score']:.4f}, "
            f"div_pen={playlist['diversity_penalty']:.4f}"
        )
        for c_rank, item in enumerate(playlist["items"], start=1):
            print(
                f"  {c_rank}. [{item['index']}] {item['label']} "
                f"(retrieval={item['retrieval_score']:.4f}, "
                f"div_pen={item['diversity_penalty']:.4f})"
            )

    all_playlist_indices = [
        int(item["index"])
        for playlist in playlists
        for item in playlist.get("items", [])
    ]
    mauve_summary = engine.compute_set_mauve_divergence(
        candidate_indices=all_playlist_indices,
        reference_library=history_library,
    )
    if mauve_summary is None:
        print("[FALLBACK] Final set MAUVE divergence: unavailable")
    else:
        print(
            "Final set MAUVE: "
            f"mauve={mauve_summary['mauve']:.4f}, "
            f"divergence={mauve_summary['mauve_divergence']:.4f}, "
            f"candidates={int(mauve_summary['candidate_count'])}, "
            f"references={int(mauve_summary['reference_count'])}"
        )

    exported = export_playlists(
        playlists=playlists,
        data_items=data,
        out_dir=str(export_cfg["out_dir"]),
        target_sr=int(export_cfg["target_sr"]),
        clip_seconds=int(export_cfg["clip_seconds"]),
        clear_existing=bool(export_cfg["clear_existing"]),
    )
    print(f"exported {len(exported)} playlist(s)")
    for playlist in exported:
        print(
            f"playlist {playlist['playlist_rank']} -> "
            f"{playlist['directory']} ({len(playlist['files'])} files, "
            f"meta={playlist['metadata_path']})"
        )


if __name__ == "__main__":
    main()
