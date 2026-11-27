#!/usr/bin/env python3
from __future__ import annotations

import csv
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

import run_evaluations as base_eval
from clap_modules.paths import RESULTS_DIR
from clap_modules.retrieval import PlaylistEngine

# =============================
# Global configuration (edit me)
# =============================

# Data/runtime settings
SEED = 7
NUM_TRACKS = 480
CLAP_DIM = 256
MERT_DIM = 256
QUERIES: list[str] = list(base_eval.DEFAULT_TEST_QUERIES)

USER_HISTORY_FOLDER = Path(base_eval.USER_HISTORY_FOLDER)
USER_HISTORY_LIMIT: int | None = None

DISLIKED_REFERENCE_FOLDER: Path | None = Path(base_eval.DISLIKED_REFERENCE_FOLDER)
DISLIKED_REFERENCE_LIMIT: int | None = None

# Hyperparameter sweep grid (Cartesian product across all lists below)
ALPHA_VALUES = [0.72]
GAMMA_VALUES = [0.9]
LAMBDA_VALUES = [0.1]
NUM_PLAYLISTS_VALUES = [3]
PLAYLIST_SIZE_VALUES = [10]
CANDIDATE_POOL_SIZE_VALUES = [120]
ENTROPY_SIGMA_VALUES = [0.0]
PREF_NORM_MODE_VALUES = ["independent_minmax_then_contrastive"]

# Optional cap on number of generated combinations (None means all)
MAX_RUNS: int | None = None

# Output settings
WRITE_CSV = True
CSV_PATH = RESULTS_DIR / "custom_mad_results.csv"


@dataclass(frozen=True)
class MadRunConfig:
    alpha: float
    gamma: float
    lambda_diversity: float
    num_playlists: int
    playlist_size: int
    candidate_pool_size: int
    entropy_sigma: float
    pref_norm_mode: str


def build_config_grid() -> list[MadRunConfig]:
    if not QUERIES:
        raise ValueError("QUERIES must contain at least one query")

    lists_with_names: list[tuple[str, list[Any]]] = [
        ("ALPHA_VALUES", ALPHA_VALUES),
        ("GAMMA_VALUES", GAMMA_VALUES),
        ("LAMBDA_VALUES", LAMBDA_VALUES),
        ("NUM_PLAYLISTS_VALUES", NUM_PLAYLISTS_VALUES),
        ("PLAYLIST_SIZE_VALUES", PLAYLIST_SIZE_VALUES),
        ("CANDIDATE_POOL_SIZE_VALUES", CANDIDATE_POOL_SIZE_VALUES),
        ("ENTROPY_SIGMA_VALUES", ENTROPY_SIGMA_VALUES),
        ("PREF_NORM_MODE_VALUES", PREF_NORM_MODE_VALUES),
    ]
    for name, values in lists_with_names:
        if not values:
            raise ValueError(f"{name} must contain at least one value")

    configs = [
        MadRunConfig(
            alpha=float(alpha),
            gamma=float(gamma),
            lambda_diversity=float(lambda_diversity),
            num_playlists=int(n_pl),
            playlist_size=int(pl_size),
            candidate_pool_size=int(pool_size),
            entropy_sigma=float(entropy_sigma),
            pref_norm_mode=str(pref_norm_mode),
        )
        for (
            alpha,
            gamma,
            lambda_diversity,
            n_pl,
            pl_size,
            pool_size,
            entropy_sigma,
            pref_norm_mode,
        ) in itertools.product(
            ALPHA_VALUES,
            GAMMA_VALUES,
            LAMBDA_VALUES,
            NUM_PLAYLISTS_VALUES,
            PLAYLIST_SIZE_VALUES,
            CANDIDATE_POOL_SIZE_VALUES,
            ENTROPY_SIGMA_VALUES,
            PREF_NORM_MODE_VALUES,
        )
    ]
    if MAX_RUNS is not None and MAX_RUNS > 0:
        configs = configs[: int(MAX_RUNS)]
    return configs


def evaluate_set_level_mad(
    engine: PlaylistEngine,
    queries: list[str],
    history_reference: list[Any],
    disliked_embeddings: np.ndarray | None,
    configs: list[MadRunConfig],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_idx, cfg in enumerate(configs, start=1):
        aggregated_indices: list[int] = []
        for query in queries:
            playlists = engine.query_best_playlists(
                keyword=query,
                num_playlists=cfg.num_playlists,
                playlist_size=cfg.playlist_size,
                candidate_pool_size=cfg.candidate_pool_size,
                alpha=cfg.alpha,
                gamma=cfg.gamma,
                diversity_weight=cfg.lambda_diversity,
                disliked_embeddings=disliked_embeddings,
                entropy_sigma=cfg.entropy_sigma,
                pref_norm_mode=cfg.pref_norm_mode,
            )
            aggregated_indices.extend(base_eval.flatten_retrieved_indices(playlists))

        mauve_summary = engine.compute_set_mauve_divergence(
            candidate_indices=aggregated_indices,
            reference_library=history_reference,
        )
        mad = (
            float(mauve_summary["mauve_divergence"])
            if mauve_summary is not None
            else float("nan")
        )
        rows.append(
            {
                "run": f"MAD-{run_idx:03d}",
                "alpha": cfg.alpha,
                "gamma": cfg.gamma,
                "lambda": cfg.lambda_diversity,
                "num_playlists": cfg.num_playlists,
                "playlist_size": cfg.playlist_size,
                "candidate_pool_size": cfg.candidate_pool_size,
                "entropy_sigma": cfg.entropy_sigma,
                "pref_norm_mode": cfg.pref_norm_mode,
                "num_queries": len(queries),
                "num_tracks_raw": len(aggregated_indices),
                "set_level_mad": mad,
            }
        )
    return rows


def print_markdown(rows: list[dict[str, Any]]) -> None:
    headers = [
        "Run",
        "alpha",
        "gamma",
        "lambda",
        "n_playlists",
        "playlist_size",
        "candidate_pool",
        "Set-Level MAD",
        "Direction",
    ]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        print(
            "| "
            + " | ".join(
                [
                    str(row["run"]),
                    f'{row["alpha"]:.3f}',
                    f'{row["gamma"]:.3f}',
                    f'{row["lambda"]:.3f}',
                    str(row["num_playlists"]),
                    str(row["playlist_size"]),
                    str(row["candidate_pool_size"]),
                    base_eval.format_metric(float(row["set_level_mad"])),
                    "Lower is better",
                ]
            )
            + " |"
        )


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "run",
        "alpha",
        "gamma",
        "lambda",
        "num_playlists",
        "playlist_size",
        "candidate_pool_size",
        "entropy_sigma",
        "pref_norm_mode",
        "num_queries",
        "num_tracks_raw",
        "set_level_mad",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    labels, clap_embeddings, mert_embeddings = base_eval.build_mock_embeddings(
        num_tracks=NUM_TRACKS,
        clap_dim=CLAP_DIM,
        mert_dim=MERT_DIM,
        seed=SEED,
    )
    models = base_eval.build_dummy_model_bundle(
        clap_dim=clap_embeddings.shape[1],
        mert_dim=mert_embeddings.shape[1],
    )

    history_reference = base_eval.load_user_history_from_folder(
        folder=USER_HISTORY_FOLDER,
        limit=USER_HISTORY_LIMIT,
    )
    print(f"Loaded user history: {USER_HISTORY_FOLDER} (files={len(history_reference)})")

    engine = PlaylistEngine(
        models=models,
        labels=labels,
        clap_embeddings=clap_embeddings,
        mert_embeddings=mert_embeddings,
        user_preference_library=history_reference,
    )

    disliked_embeddings: np.ndarray | None = None
    if DISLIKED_REFERENCE_FOLDER is not None:
        disliked_reference = base_eval.load_user_history_from_folder(
            folder=DISLIKED_REFERENCE_FOLDER,
            limit=DISLIKED_REFERENCE_LIMIT,
        )
        print(
            f"Loaded disliked references: {DISLIKED_REFERENCE_FOLDER} "
            f"(files={len(disliked_reference)})"
        )
        disliked_embeddings = engine._resolve_user_pref_mert_embeddings(disliked_reference)
        if disliked_embeddings is None or len(disliked_embeddings) == 0:
            print("[FALLBACK] disliked references resolved no usable embeddings; using no disliked signal")
            disliked_embeddings = None

    configs = build_config_grid()
    print(f"Running {len(configs)} configurable MAD test(s)")

    rows = evaluate_set_level_mad(
        engine=engine,
        queries=list(QUERIES),
        history_reference=history_reference,
        disliked_embeddings=disliked_embeddings,
        configs=configs,
    )
    print_markdown(rows)

    if WRITE_CSV:
        write_csv(rows, CSV_PATH)
        print(f"\nSaved custom MAD results to: {CSV_PATH}")


if __name__ == "__main__":
    main()
