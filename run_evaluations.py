#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


# Optional dependency guard for environments without libsndfile.
try:
    import soundfile as _soundfile  # noqa: F401
except Exception:
    soundfile_stub = types.ModuleType("soundfile")

    def _missing_soundfile(*_: Any, **__: Any) -> Any:
        raise ModuleNotFoundError(
            "soundfile is required for audio-path/bytes preference entries. "
            "Install `soundfile` to enable those code paths."
        )

    soundfile_stub.read = _missing_soundfile
    soundfile_stub.write = _missing_soundfile
    sys.modules["soundfile"] = soundfile_stub

# Optional dependency guard for environments without HuggingFace datasets.
try:
    import datasets as _datasets  # noqa: F401
except Exception:
    datasets_stub = types.ModuleType("datasets")

    class _AudioPlaceholder:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    def _missing_datasets(*_: Any, **__: Any) -> Any:
        raise ModuleNotFoundError(
            "datasets is required for MusicCaps/data-indexing paths. "
            "Install `datasets` to enable those code paths."
        )

    datasets_stub.Audio = _AudioPlaceholder
    datasets_stub.load_dataset = _missing_datasets
    sys.modules["datasets"] = datasets_stub

# Optional dependency guard for environments without transformers.
try:
    import transformers as _transformers  # noqa: F401
except Exception:
    transformers_stub = types.ModuleType("transformers")

    class _TransformersPlaceholder:
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise ModuleNotFoundError(
                "transformers is required for loading real CLAP/MERT models. "
                "Install `transformers` to enable those code paths."
            )

    transformers_stub.AutoFeatureExtractor = _TransformersPlaceholder
    transformers_stub.AutoModel = _TransformersPlaceholder
    transformers_stub.ClapModel = _TransformersPlaceholder
    transformers_stub.ClapProcessor = _TransformersPlaceholder
    sys.modules["transformers"] = transformers_stub

from clap_modules.models import ModelBundle
from clap_modules.paths import DISLIKED_REFERENCE_FOLDER, RESULTS_DIR, USER_HISTORY_FOLDER
from clap_modules.retrieval import PlaylistEngine


DEFAULT_TEST_QUERIES: list[str] = [
    "70s acoustic jazz funk",
    "Ambient space synth",
    "High-BPM workout electronic",
    "Lo-fi hip hop chill study beats",
    "Melancholic classical piano solo",
    "Upbeat city pop with female vocals",
    "mathrock with complex rhythm",
    "Dark cinematic orchestral piece",
    "Ethereal dream pop",
    "groovy drum and bass song",
]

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


@dataclass(frozen=True)
class RunConfig:
    run_name: str
    alpha: float
    gamma: float
    lambda_diversity: float


@dataclass(frozen=True)
class QueryEval:
    query_idx: int
    query: str
    retrieved_indices: list[int]


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    return (matrix / norms).astype(np.float32)


def flatten_retrieved_indices(playlists: list[dict[str, Any]]) -> list[int]:
    out: list[int] = []
    for playlist in playlists:
        for item in playlist.get("items", []):
            out.append(int(item["index"]))
    return out


def mean_disliked_affinity(
    candidate_indices: list[int],
    mert_embeddings: np.ndarray,
    disliked_embeddings: np.ndarray,
) -> float:
    if len(candidate_indices) == 0:
        return float("nan")
    if disliked_embeddings.size == 0:
        return float("nan")
    cand = mert_embeddings[np.asarray(candidate_indices, dtype=np.int64)]
    neg = normalize_rows(np.asarray(disliked_embeddings, dtype=np.float32))
    sims = cand @ neg.T
    return float(np.mean(sims))


def mean_pairwise_cosine(candidate_indices: list[int], mert_embeddings: np.ndarray) -> float:
    if len(candidate_indices) < 2:
        return 0.0
    subset = mert_embeddings[np.asarray(candidate_indices, dtype=np.int64)]
    sim = subset @ subset.T
    tri_i, tri_j = np.triu_indices(sim.shape[0], k=1)
    if tri_i.size == 0:
        return 0.0
    return float(np.mean(sim[tri_i, tri_j]))


def nanmean(values: list[float]) -> float:
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    if np.isnan(arr).all():
        return float("nan")
    return float(np.nanmean(arr))


def format_metric(value: float) -> str:
    if np.isnan(value):
        return "N/A"
    if np.isposinf(value):
        return "inf"
    if np.isneginf(value):
        return "-inf"
    return f"{value:.4f}"


def query_run(
    engine: PlaylistEngine,
    keyword: str,
    cfg: RunConfig,
    num_playlists: int,
    playlist_size: int,
    candidate_pool_size: int,
    disliked_embeddings: np.ndarray | None = None,
) -> list[int]:
    playlists = engine.query_best_playlists(
        keyword=keyword,
        num_playlists=num_playlists,
        playlist_size=playlist_size,
        candidate_pool_size=candidate_pool_size,
        alpha=cfg.alpha,
        gamma=cfg.gamma,
        diversity_weight=cfg.lambda_diversity,
        disliked_embeddings=disliked_embeddings,
        entropy_sigma=0.0,  # Required for evaluation reproducibility.
    )
    return flatten_retrieved_indices(playlists)


def collect_query_runs(
    engine: PlaylistEngine,
    queries: list[str],
    cfg: RunConfig,
    num_playlists: int,
    playlist_size: int,
    candidate_pool_size: int,
    disliked_embeddings: np.ndarray | None = None,
) -> list[QueryEval]:
    runs: list[QueryEval] = []
    for i, query in enumerate(queries):
        retrieved = query_run(
            engine=engine,
            keyword=query,
            cfg=cfg,
            num_playlists=num_playlists,
            playlist_size=playlist_size,
            candidate_pool_size=candidate_pool_size,
            disliked_embeddings=disliked_embeddings,
        )
        runs.append(QueryEval(query_idx=i, query=query, retrieved_indices=retrieved))
    return runs


def evaluate_experiment_a(
    engine: PlaylistEngine,
    queries: list[str],
    history_reference: list[Any],
    num_playlists: int,
    playlist_size: int,
    candidate_pool_size: int,
    disliked_embeddings: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    configs = [
        RunConfig("Baseline", alpha=1.0, gamma=0.0, lambda_diversity=0.3),
        RunConfig("Hybrid", alpha=0.5, gamma=0.0, lambda_diversity=0.3),
    ]
    summary_rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for cfg in configs:
        query_results = collect_query_runs(
            engine=engine,
            queries=queries,
            cfg=cfg,
            num_playlists=num_playlists,
            playlist_size=playlist_size,
            candidate_pool_size=candidate_pool_size,
            disliked_embeddings=disliked_embeddings,
        )
        aggregated_indices = [
            idx for query_eval in query_results for idx in query_eval.retrieved_indices
        ]

        # CRITICAL: exactly one MAUVE call per configuration, on the aggregated set.
        mauve_summary = engine.compute_set_mauve_divergence(
            candidate_indices=aggregated_indices,
            reference_library=history_reference,
        )
        mad = (
            float(mauve_summary["mauve_divergence"])
            if mauve_summary is not None
            else float("nan")
        )

        summary_rows.append(
            {
                "experiment": "A: Preference Tradeoff",
                "run": cfg.run_name,
                "alpha": cfg.alpha,
                "gamma": cfg.gamma,
                "lambda": cfg.lambda_diversity,
                "metric": "Set-Level MAD",
                "value": mad,
            }
        )

        for row in query_results:
            csv_rows.append(
                {
                    "experiment": "A",
                    "run": cfg.run_name,
                    "query_idx": row.query_idx,
                    "query": row.query,
                    "alpha": cfg.alpha,
                    "gamma": cfg.gamma,
                    "lambda": cfg.lambda_diversity,
                    "num_tracks": len(row.retrieved_indices),
                    "set_level_mad": "",
                    "disliked_affinity": "",
                    "intra_playlist_redundancy": "",
                }
            )

        csv_rows.append(
            {
                "experiment": "A",
                "run": cfg.run_name,
                "query_idx": "ALL",
                "query": "__aggregated_set__",
                "alpha": cfg.alpha,
                "gamma": cfg.gamma,
                "lambda": cfg.lambda_diversity,
                "num_tracks": len(aggregated_indices),
                "set_level_mad": mad,
                "disliked_affinity": "",
                "intra_playlist_redundancy": "",
            }
        )

    return summary_rows, csv_rows


def evaluate_experiment_b(
    engine: PlaylistEngine,
    queries: list[str],
    disliked_embeddings: np.ndarray,
    num_playlists: int,
    playlist_size: int,
    candidate_pool_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    configs = [
        RunConfig("Positive-Only", alpha=0.5, gamma=0.0, lambda_diversity=0.3),
        RunConfig("Contrastive", alpha=0.5, gamma=1.0, lambda_diversity=0.3),
    ]
    summary_rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for cfg in configs:
        query_results = collect_query_runs(
            engine=engine,
            queries=queries,
            cfg=cfg,
            num_playlists=num_playlists,
            playlist_size=playlist_size,
            candidate_pool_size=candidate_pool_size,
            disliked_embeddings=disliked_embeddings,
        )
        per_query_metric: list[float] = []
        for row in query_results:
            affinity = mean_disliked_affinity(
                candidate_indices=row.retrieved_indices,
                mert_embeddings=engine.mert_embeddings,
                disliked_embeddings=disliked_embeddings,
            )
            per_query_metric.append(affinity)
            csv_rows.append(
                {
                    "experiment": "B",
                    "run": cfg.run_name,
                    "query_idx": row.query_idx,
                    "query": row.query,
                    "alpha": cfg.alpha,
                    "gamma": cfg.gamma,
                    "lambda": cfg.lambda_diversity,
                    "num_tracks": len(row.retrieved_indices),
                    "set_level_mad": "",
                    "disliked_affinity": affinity,
                    "intra_playlist_redundancy": "",
                }
            )

        summary_rows.append(
            {
                "experiment": "B: Contrastive Repulsion",
                "run": cfg.run_name,
                "alpha": cfg.alpha,
                "gamma": cfg.gamma,
                "lambda": cfg.lambda_diversity,
                "metric": "Disliked Affinity",
                "value": nanmean(per_query_metric),
            }
        )

    return summary_rows, csv_rows


def evaluate_experiment_c(
    engine: PlaylistEngine,
    queries: list[str],
    num_playlists: int,
    playlist_size: int,
    candidate_pool_size: int,
    disliked_embeddings: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    configs = [
        RunConfig("Greedy", alpha=0.5, gamma=0.0, lambda_diversity=0.0),
        RunConfig("Diverse", alpha=0.5, gamma=0.0, lambda_diversity=0.4),
    ]
    summary_rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for cfg in configs:
        query_results = collect_query_runs(
            engine=engine,
            queries=queries,
            cfg=cfg,
            num_playlists=num_playlists,
            playlist_size=playlist_size,
            candidate_pool_size=candidate_pool_size,
            disliked_embeddings=disliked_embeddings,
        )
        per_query_metric: list[float] = []
        for row in query_results:
            redundancy = mean_pairwise_cosine(
                candidate_indices=row.retrieved_indices,
                mert_embeddings=engine.mert_embeddings,
            )
            per_query_metric.append(redundancy)
            csv_rows.append(
                {
                    "experiment": "C",
                    "run": cfg.run_name,
                    "query_idx": row.query_idx,
                    "query": row.query,
                    "alpha": cfg.alpha,
                    "gamma": cfg.gamma,
                    "lambda": cfg.lambda_diversity,
                    "num_tracks": len(row.retrieved_indices),
                    "set_level_mad": "",
                    "disliked_affinity": "",
                    "intra_playlist_redundancy": redundancy,
                }
            )

        summary_rows.append(
            {
                "experiment": "C: Submodular Diversity",
                "run": cfg.run_name,
                "alpha": cfg.alpha,
                "gamma": cfg.gamma,
                "lambda": cfg.lambda_diversity,
                "metric": "Intra-Playlist Redundancy",
                "value": nanmean(per_query_metric),
            }
        )

    return summary_rows, csv_rows


def print_markdown_summary(summary_rows: list[dict[str, Any]]) -> None:
    headers = ["Experiment", "Run", "alpha", "gamma", "lambda", "Metric", "Value", "Direction"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in summary_rows:
        print(
            "| "
            + " | ".join(
                [
                    str(row["experiment"]),
                    str(row["run"]),
                    f'{row["alpha"]:.2f}',
                    f'{row["gamma"]:.2f}',
                    f'{row["lambda"]:.2f}',
                    str(row["metric"]),
                    format_metric(float(row["value"])),
                    "Lower is better",
                ]
            )
            + " |"
        )


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "experiment",
        "run",
        "query_idx",
        "query",
        "alpha",
        "gamma",
        "lambda",
        "num_tracks",
        "set_level_mad",
        "disliked_affinity",
        "intra_playlist_redundancy",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


class DummyClapProcessor:
    def __init__(self, max_len: int = 32) -> None:
        self.max_len = max_len

    def __call__(
        self,
        text: list[str] | str,
        return_tensors: str = "pt",
        padding: bool = True,
    ) -> dict[str, torch.Tensor]:
        del return_tensors, padding
        text_list = [text] if isinstance(text, str) else list(text)
        batch = np.zeros((len(text_list), self.max_len), dtype=np.int64)
        for i, phrase in enumerate(text_list):
            encoded = phrase.encode("utf-8", errors="ignore")[: self.max_len]
            if not encoded:
                continue
            batch[i, : len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
        return {"input_ids": torch.from_numpy(batch)}


class DummyClapModel(torch.nn.Module):
    def __init__(self, output_dim: int, vocab_size: int = 256) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, output_dim)

    def get_text_features(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        x = input_ids.clamp(min=0, max=self.embedding.num_embeddings - 1)
        hidden = self.embedding(x)
        pooled = hidden.mean(dim=1)
        return torch.nn.functional.normalize(pooled, dim=1)


class DummyMertFeatureExtractor:
    def __call__(
        self,
        waves: list[np.ndarray],
        sampling_rate: int = 24_000,
        return_tensors: str = "pt",
        padding: bool = True,
    ) -> dict[str, torch.Tensor]:
        del sampling_rate, return_tensors, padding
        max_len = max(len(np.asarray(w).reshape(-1)) for w in waves)
        batch = np.zeros((len(waves), max_len), dtype=np.float32)
        mask = np.zeros((len(waves), max_len), dtype=np.int64)
        for i, wave in enumerate(waves):
            arr = np.asarray(wave, dtype=np.float32).reshape(-1)
            batch[i, : len(arr)] = arr
            mask[i, : len(arr)] = 1
        return {
            "input_values": torch.from_numpy(batch),
            "attention_mask": torch.from_numpy(mask),
        }


class DummyMertOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class DummyMertModel(torch.nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(1, hidden_dim)

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **_: Any,
    ) -> DummyMertOutput:
        del attention_mask
        hidden = self.proj(input_values.unsqueeze(-1))
        return DummyMertOutput(last_hidden_state=hidden)


def build_dummy_model_bundle(clap_dim: int, mert_dim: int) -> ModelBundle:
    return ModelBundle(
        device=torch.device("cpu"),
        clap_processor=DummyClapProcessor(),
        clap_model=DummyClapModel(output_dim=clap_dim),
        mert_feature_extractor=DummyMertFeatureExtractor(),
        mert_model=DummyMertModel(hidden_dim=mert_dim),
    )


def sample_history_and_disliked_indices(
    num_tracks: int,
    history_size: int,
    disliked_size: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    order = np.arange(num_tracks, dtype=np.int64)
    rng.shuffle(order)
    hist_n = min(max(history_size, 1), num_tracks)
    history = order[:hist_n].tolist()
    remainder = order[hist_n:]

    dis_n = min(max(disliked_size, 1), num_tracks)
    if len(remainder) >= dis_n:
        disliked = remainder[:dis_n].tolist()
    else:
        disliked = rng.choice(order, size=dis_n, replace=False).tolist()
    return history, disliked


def build_mock_embeddings(
    num_tracks: int,
    clap_dim: int,
    mert_dim: int,
    seed: int,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = [f"track_{i:05d}" for i in range(num_tracks)]
    clap_embeddings = normalize_rows(rng.standard_normal((num_tracks, clap_dim)).astype(np.float32))
    mert_embeddings = normalize_rows(rng.standard_normal((num_tracks, mert_dim)).astype(np.float32))
    return labels, clap_embeddings, mert_embeddings


def load_user_history_from_folder(folder: Path, limit: int | None = None) -> list[str]:
    if not folder.exists():
        raise FileNotFoundError(f"user history folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"user history path is not a folder: {folder}")

    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS]
    files = sorted(files, key=lambda p: str(p))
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
    files = unique_files
    if limit is not None and limit > 0:
        files = files[:limit]
    if not files:
        raise ValueError(
            f"No audio files found in user history folder: {folder} "
            f"(supported: {sorted(AUDIO_EXTENSIONS)})"
        )
    return [str(p) for p in files]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ablation evaluations for PlaylistEngine (A/B/C study)."
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-playlists", type=int, default=3)
    parser.add_argument("--playlist-size", type=int, default=5)
    parser.add_argument("--candidate-pool-size", type=int, default=120)
    parser.add_argument("--num-tracks", type=int, default=480)
    parser.add_argument("--clap-dim", type=int, default=256)
    parser.add_argument("--mert-dim", type=int, default=256)
    parser.add_argument("--history-size", type=int, default=40)
    parser.add_argument("--disliked-size", type=int, default=40)
    parser.add_argument(
        "--user-history-folder",
        type=Path,
        default=USER_HISTORY_FOLDER,
        help=(
            "Folder containing user history audio files. "
            f"Defaults to {USER_HISTORY_FOLDER}."
        ),
    )
    parser.add_argument(
        "--user-history-limit",
        type=int,
        default=None,
        help="Optional max number of history audio files loaded from --user-history-folder.",
    )
    parser.add_argument(
        "--disliked-reference-folder",
        type=Path,
        default=DISLIKED_REFERENCE_FOLDER,
        help=(
            "Folder containing disliked reference audio files used by contrastive runs. "
            f"Defaults to {DISLIKED_REFERENCE_FOLDER}."
        ),
    )
    parser.add_argument(
        "--disliked-reference-limit",
        type=int,
        default=None,
        help="Optional max number of disliked reference audio files loaded from --disliked-reference-folder.",
    )
    parser.add_argument(
        "--queries",
        nargs="*",
        default=None,
        help="Optional custom query list. Must contain exactly 10 queries.",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=RESULTS_DIR / "evaluation_results.csv",
        help="Where to save per-query metrics CSV.",
    )
    parser.add_argument(
        "--skip-csv",
        action="store_true",
        help="Disable CSV export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    queries = DEFAULT_TEST_QUERIES if args.queries is None else list(args.queries)
    if len(queries) != 10:
        raise ValueError(f"Exactly 10 test queries are required, got {len(queries)}")

    labels, clap_embeddings, mert_embeddings = build_mock_embeddings(
        num_tracks=args.num_tracks,
        clap_dim=args.clap_dim,
        mert_dim=args.mert_dim,
        seed=args.seed,
    )
    history_indices, disliked_indices = sample_history_and_disliked_indices(
        num_tracks=len(labels),
        history_size=args.history_size,
        disliked_size=args.disliked_size,
        seed=args.seed + 1,
    )
    history_reference: list[Any]
    if args.user_history_folder is not None:
        history_reference = load_user_history_from_folder(
            folder=args.user_history_folder,
            limit=args.user_history_limit,
        )
        print(
            f"Loaded user history from folder: {args.user_history_folder} "
            f"(files={len(history_reference)})"
        )
    else:
        history_reference = history_indices

    models = build_dummy_model_bundle(
        clap_dim=clap_embeddings.shape[1],
        mert_dim=mert_embeddings.shape[1],
    )
    engine = PlaylistEngine(
        models=models,
        labels=labels,
        clap_embeddings=clap_embeddings,
        mert_embeddings=mert_embeddings,
        user_preference_library=history_reference,
    )

    disliked_embeddings: np.ndarray | None = None
    if args.disliked_reference_folder is not None:
        try:
            disliked_reference = load_user_history_from_folder(
                folder=args.disliked_reference_folder,
                limit=args.disliked_reference_limit,
            )
            print(
                f"Loaded disliked references from folder: {args.disliked_reference_folder} "
                f"(files={len(disliked_reference)})"
            )
            disliked_embeddings = engine._resolve_user_pref_mert_embeddings(disliked_reference)
            if disliked_embeddings is None or len(disliked_embeddings) == 0:
                print(
                    "[FALLBACK] disliked references: "
                    "folder resolved no usable embeddings; using random mocked disliked indices"
                )
                disliked_embeddings = None
        except Exception as exc:
            print(
                "[FALLBACK] disliked references: "
                f"failed to load from folder ({exc}); using random mocked disliked indices"
            )

    if disliked_embeddings is None:
        disliked_embeddings = mert_embeddings[np.asarray(disliked_indices, dtype=np.int64)]

    summary_a, csv_a = evaluate_experiment_a(
        engine=engine,
        queries=queries,
        history_reference=history_reference,
        num_playlists=args.num_playlists,
        playlist_size=args.playlist_size,
        candidate_pool_size=args.candidate_pool_size,
        disliked_embeddings=disliked_embeddings,
    )
    summary_b, csv_b = evaluate_experiment_b(
        engine=engine,
        queries=queries,
        disliked_embeddings=disliked_embeddings,
        num_playlists=args.num_playlists,
        playlist_size=args.playlist_size,
        candidate_pool_size=args.candidate_pool_size,
    )
    summary_c, csv_c = evaluate_experiment_c(
        engine=engine,
        queries=queries,
        num_playlists=args.num_playlists,
        playlist_size=args.playlist_size,
        candidate_pool_size=args.candidate_pool_size,
        disliked_embeddings=disliked_embeddings,
    )

    summary_rows = summary_a + summary_b + summary_c
    detailed_rows = csv_a + csv_b + csv_c

    print_markdown_summary(summary_rows)

    if not args.skip_csv:
        write_csv(detailed_rows, args.csv_path)
        print(f"\nSaved per-query metrics to: {args.csv_path}")


if __name__ == "__main__":
    main()
