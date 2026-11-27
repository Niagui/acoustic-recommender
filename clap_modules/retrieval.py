from __future__ import annotations
import hashlib
import io
import json
from math import gcd
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.amp import autocast

from .audio import decode_example_audio, process_file_audio
from .models import ModelBundle, pool_mert_hidden, to_model_device
from .progress import tqdm


class PlaylistEngine:
    def __init__(
        self,
        models: ModelBundle,
        labels: list[str] | np.ndarray,
        clap_embeddings: np.ndarray,
        mert_embeddings: np.ndarray | None,
        user_preference_library: list[Any] | None = None,
        max_seconds: int | float | None = 10,
    ) -> None:
        """Initialize retrieval state and pre-normalized embedding libraries.

        Input:
        - models: `ModelBundle` with CLAP/MERT components.
        - labels: list/array length `N` mapping each row to a track identifier.
        - clap_embeddings: float-like array shape `(N, D_clap)`.
        - mert_embeddings: optional float-like array shape `(N, D_mert)`.
        - user_preference_library: optional heterogeneous preference objects (indices, labels, paths, audio).
        - max_seconds: optional duration cap when loading preference audio from paths/bytes.

        Output:
        - none; stores normalized embeddings and lookup/cache structures on `self`.
        """
        self.models = models
        self.labels = [str(label) for label in labels]
        # Keep embedding libraries unit-normalized so matrix multiply equals cosine similarity.
        self.clap_embeddings = self._normalize_rows(np.asarray(clap_embeddings, dtype=np.float32))
        self.mert_embeddings = (
            self._normalize_rows(np.asarray(mert_embeddings, dtype=np.float32))
            if mert_embeddings is not None
            else None
        )
        self.max_seconds = max_seconds
        self.user_preference_library = list(user_preference_library or [])
        self._mauve_audio_cache: dict[tuple[int, tuple[float, ...]], float] = {}
        self._seen_pref_dedupe_stats: set[tuple[int, int]] = set()
        self._label_to_idx = {str(label): i for i, label in enumerate(self.labels)}

        if len(self.labels) != len(self.clap_embeddings):
            raise ValueError("labels and clap_embeddings length mismatch")
        if self.mert_embeddings is not None and len(self.labels) != len(self.mert_embeddings):
            raise ValueError("labels and mert_embeddings length mismatch")

    @staticmethod
    def _report_fallback(context: str, detail: str) -> None:
        """Emit a standardized log line when a fallback path is used."""
        print(f"[FALLBACK] {context}: {detail}")

    @staticmethod
    def _normalize_rows(arr: np.ndarray) -> np.ndarray:
        """L2-normalize each row of a 2D matrix.

        Input:
        - arr: numeric array shape `(N, D)`.

        Output:
        - float32 array shape `(N, D)` with unit-norm rows.
        """
        denom = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return (arr / denom).astype(np.float32)

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        """L2-normalize a 1D embedding vector.

        Input:
        - vec: numeric array-like shape `(D,)`.

        Output:
        - float32 array shape `(D,)` scaled to near-unit norm.
        """
        vec = np.asarray(vec, dtype=np.float32)
        return vec / (np.linalg.norm(vec) + 1e-12)

    @staticmethod
    def _minmax(values: np.ndarray) -> np.ndarray:
        """Apply min-max scaling to one score vector.

        Input:
        - values: numeric array-like shape `(N,)`.

        Output:
        - float32 array shape `(N,)` where min maps to 0 and max maps to 1.
        """
        values = np.asarray(values, dtype=np.float32)
        lo = np.min(values)
        hi = np.max(values)
        return (values - lo) / (hi - lo + 1e-12)

    @staticmethod
    def _dedupe_embedding_rows(
        embs: np.ndarray,
        cosine_threshold: float = 0.999,
    ) -> np.ndarray:
        """Drop near-duplicate normalized embedding rows by cosine similarity.

        Input:
        - embs: float-like array shape `(R, D)` with approximately unit-norm rows.
        - cosine_threshold: rows with cosine similarity >= threshold are treated as duplicates.

        Output:
        - float32 array with duplicate rows removed while keeping first occurrence order.
        """
        arr = np.asarray(embs, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"embs must be 2D, got shape {arr.shape}")
        if arr.shape[0] <= 1:
            return arr
        if not (-1.0 <= cosine_threshold <= 1.0):
            raise ValueError(f"cosine_threshold must be in [-1, 1], got {cosine_threshold}")

        keep: list[int] = [0]
        for i in range(1, arr.shape[0]):
            sims = arr[np.asarray(keep, dtype=np.int64)] @ arr[i]
            if float(np.max(sims)) < cosine_threshold:
                keep.append(i)

        return arr[np.asarray(keep, dtype=np.int64)]

    @staticmethod
    def _song_key(label: str) -> str:
        """Build a normalized song identity key from a label string."""
        return " ".join(str(label).strip().casefold().split())

    @staticmethod
    def _top_k_mean_similarity(sim_matrix: np.ndarray, top_k: int = 3) -> np.ndarray:
        """Average top-k cosine similarities for each row in a similarity matrix."""
        if sim_matrix.ndim != 2:
            raise ValueError(f"sim_matrix must be 2D, got shape {sim_matrix.shape}")
        if sim_matrix.shape[1] == 0:
            return np.zeros((sim_matrix.shape[0],), dtype=np.float32)

        k = min(max(int(top_k), 1), sim_matrix.shape[1])
        if k == 1:
            return np.max(sim_matrix, axis=1).astype(np.float32)

        # Average only strongest matches to reduce sensitivity to noisy reference rows.
        top_k_sims = np.sort(sim_matrix, axis=1)[:, -k:]
        return np.mean(top_k_sims, axis=1).astype(np.float32)

    def _prepare_wave_24k(self, wave: np.ndarray, sr: int) -> np.ndarray:
        """Convert arbitrary waveform-like input to mono float32 at 24 kHz."""
        arr = np.asarray(wave, dtype=np.float32)
        if arr.ndim == 0:
            raise ValueError("waveform must be at least 1D")
        if arr.ndim > 1:
            # Assume smallest dimension is channel-like and mix it down.
            channel_axis = int(np.argmin(arr.shape))
            arr = arr.mean(axis=channel_axis)
            if arr.ndim > 1:
                arr = arr.reshape(-1)

        if sr != 24_000:
            common = gcd(int(sr), 24_000)
            arr = resample_poly(arr, 24_000 // common, int(sr) // common).astype(np.float32)

        if self.max_seconds is not None and self.max_seconds > 0:
            max_len = int(24_000 * self.max_seconds)
            # Enforce consistent clip length before batch embedding.
            if len(arr) > max_len:
                arr = arr[:max_len]
            elif len(arr) < max_len:
                arr = np.pad(arr, (0, max_len - len(arr)))
        return arr.astype(np.float32)

    def _mert_embed_waveforms(
        self,
        waves: list[np.ndarray],
        sample_rate: int = 24_000,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Encode raw waveforms into normalized MERT embeddings.

        Input:
        - waves: list of mono waveform arrays; each shape `(num_samples,)`.
        - sample_rate: sampling rate for all waveforms.
        - batch_size: number of waveforms per inference step.

        Output:
        - float32 array shape `(len(waves), D_mert)`; returns `(0, D_mert)` or `(0, 0)` when empty.
        """
        if not waves:
            self._report_fallback(
                "_mert_embed_waveforms",
                "no waveforms to encode; returning empty embedding matrix",
            )
            if self.mert_embeddings is None:
                return np.zeros((0, 0), dtype=np.float32)
            return np.zeros((0, self.mert_embeddings.shape[1]), dtype=np.float32)

        dtype = next(self.models.mert_model.parameters()).dtype
        out: list[np.ndarray] = []
        autocast_device = "cuda" if self.models.device.type == "cuda" else "cpu"

        for start in tqdm(
            range(0, len(waves), batch_size),
            total=(len(waves) + batch_size - 1) // batch_size,
            desc="Embedding user preference audio (MERT)",
            unit="batch",
            disable=(len(waves) <= batch_size),
        ):
            batch_waves = [np.asarray(w, dtype=np.float32) for w in waves[start : start + batch_size]]
            with torch.no_grad():
                mert_inputs = self.models.mert_feature_extractor(
                    batch_waves,
                    sampling_rate=sample_rate,
                    return_tensors="pt",
                    padding=True,
                )
                mert_inputs = to_model_device(mert_inputs, self.models.device, dtype)
                with autocast(
                    device_type=autocast_device,
                    enabled=(self.models.device.type == "cuda"),
                ):
                    mert_out = self.models.mert_model(**mert_inputs)
                hidden = mert_out.last_hidden_state
                mask = mert_inputs.get("attention_mask")
                emb = pool_mert_hidden(hidden, mask, self.models.mert_model)
            out.append(emb.detach().cpu().float().numpy())

        arr = np.concatenate(out, axis=0)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr.astype(np.float32)

    def _resolve_user_pref_mert_embeddings(
        self,
        user_preference_library: list[Any],
    ) -> np.ndarray | None:
        """Resolve user preference objects into a reference MERT embedding matrix.

        Input:
        - user_preference_library: list containing any of:
          index ints, label strings, file paths, tensors/arrays, or dicts with embedding/index/label/path/audio.

        Output:
        - float32 array shape `(R, D_mert)` with normalized rows, or `None` when nothing valid resolves.
        """
        if not user_preference_library or self.mert_embeddings is None:
            if not user_preference_library:
                self._report_fallback(
                    "_resolve_user_pref_mert_embeddings",
                    "empty preference library; no reference embeddings resolved",
                )
            if self.mert_embeddings is None:
                self._report_fallback(
                    "_resolve_user_pref_mert_embeddings",
                    "MERT embeddings unavailable; cannot resolve references",
                )
            return None

        embed_dim = int(self.mert_embeddings.shape[1])
        # `resolved` stores direct embedding refs; `waves_to_encode` stores raw audio refs.
        # Track seen references to avoid over-weighting repeated user-history entries.
        resolved: list[np.ndarray] = []
        waves_to_encode: list[np.ndarray] = []
        seen_indices: set[int] = set()
        seen_paths: set[str] = set()
        seen_embedding_hashes: set[bytes] = set()
        seen_wave_hashes: set[bytes] = set()

        def _fingerprint_f32(arr: np.ndarray) -> bytes:
            contiguous = np.ascontiguousarray(arr, dtype=np.float32)
            return hashlib.blake2b(contiguous.view(np.uint8), digest_size=16).digest()

        def append_embedding(vec: np.ndarray) -> None:
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            if arr.shape[0] != embed_dim:
                return
            key = _fingerprint_f32(arr)
            if key in seen_embedding_hashes:
                return
            seen_embedding_hashes.add(key)
            resolved.append(arr)

        def append_wave(wave: np.ndarray, sr: int) -> None:
            prepared = self._prepare_wave_24k(wave, int(sr))
            key = _fingerprint_f32(prepared)
            if key in seen_wave_hashes:
                return
            seen_wave_hashes.add(key)
            waves_to_encode.append(prepared)

        def canonical_path_key(path_value: str | Path) -> str:
            path_obj = Path(path_value).expanduser()
            try:
                return str(path_obj.resolve())
            except Exception:
                return str(path_obj.absolute())

        def append_from_idx(index: int) -> None:
            """Append one in-memory MERT embedding row by index when index is valid."""
            if index in seen_indices:
                return
            if 0 <= index < len(self.mert_embeddings):
                seen_indices.add(index)
                append_embedding(self.mert_embeddings[index])

        for item in user_preference_library:
            if item is None:
                continue

            if isinstance(item, (bytes, bytearray)):
                try:
                    wave, sr = sf.read(io.BytesIO(item), dtype="float32")
                    append_wave(wave, int(sr))
                except Exception as exc:
                    print(f"[WARN] Skipping raw bytes user preference audio: {exc}")
                continue

            if isinstance(item, (int, np.integer)):
                append_from_idx(int(item))
                continue

            if isinstance(item, str):
                value = item.strip()
                if value in self._label_to_idx:
                    append_from_idx(self._label_to_idx[value])
                    continue
                if Path(value).is_file():
                    path_key = canonical_path_key(value)
                    if path_key in seen_paths:
                        continue
                    seen_paths.add(path_key)
                    try:
                        wave = process_file_audio(value, target_sr=24_000, seconds=self.max_seconds)
                        append_wave(wave, 24_000)
                    except Exception as exc:
                        print(f"[WARN] Skipping user preference path {value}: {exc}")
                continue

            if isinstance(item, torch.Tensor):
                arr = item.detach().cpu().float().numpy()
                if arr.ndim == 1 and arr.shape[0] == embed_dim:
                    append_embedding(arr)
                elif arr.ndim == 2 and arr.shape[1] == embed_dim:
                    for row in arr:
                        append_embedding(row)
                continue

            if isinstance(item, np.ndarray):
                arr = item.astype(np.float32)
                if arr.ndim == 1 and arr.shape[0] == embed_dim:
                    append_embedding(arr)
                elif arr.ndim == 2 and arr.shape[1] == embed_dim:
                    for row in arr:
                        append_embedding(row)
                else:
                    append_wave(arr, 24_000)
                continue

            if isinstance(item, dict):
                if "mert_embedding" in item:
                    arr = np.asarray(item["mert_embedding"], dtype=np.float32)
                    if arr.ndim == 1 and arr.shape[0] == embed_dim:
                        append_embedding(arr)
                    elif arr.ndim == 2 and arr.shape[1] == embed_dim:
                        for row in arr:
                            append_embedding(row)
                    continue

                if "index" in item and item["index"] is not None:
                    try:
                        append_from_idx(int(item["index"]))
                        continue
                    except Exception:
                        pass

                if "label" in item and str(item["label"]) in self._label_to_idx:
                    append_from_idx(self._label_to_idx[str(item["label"])])
                    continue

                if "path" in item and item["path"] is not None:
                    path_value = str(item["path"])
                    if Path(path_value).is_file():
                        path_key = canonical_path_key(path_value)
                        if path_key in seen_paths:
                            continue
                        seen_paths.add(path_key)
                        try:
                            wave = process_file_audio(
                                path_value,
                                target_sr=24_000,
                                seconds=self.max_seconds,
                            )
                            append_wave(wave, 24_000)
                        except Exception as exc:
                            print(f"[WARN] Skipping user preference path {path_value}: {exc}")
                        continue

                if "audio" in item:
                    try:
                        audio_val = item["audio"]
                        if isinstance(audio_val, np.ndarray):
                            sr_hint = int(
                                item.get("sampling_rate")
                                or item.get("sample_rate")
                                or item.get("sr")
                                or 24_000
                            )
                            append_wave(audio_val, sr_hint)
                            continue
                        if isinstance(audio_val, (bytes, bytearray)):
                            wave, sr = sf.read(io.BytesIO(audio_val), dtype="float32")
                            append_wave(wave, int(sr))
                            continue
                        if isinstance(audio_val, dict):
                            wave, sr = decode_example_audio({"audio": audio_val})
                            append_wave(wave, int(sr))
                            continue
                        if isinstance(audio_val, (str, Path)):
                            audio_path = Path(audio_val)
                            if audio_path.is_file():
                                path_key = canonical_path_key(audio_path)
                                if path_key in seen_paths:
                                    continue
                                seen_paths.add(path_key)
                            wave, sr = sf.read(str(audio_val), dtype="float32")
                            append_wave(wave, int(sr))
                            continue
                    except Exception as exc:
                        print(f"[WARN] Skipping user preference audio object: {exc}")

        if waves_to_encode:
            encoded = self._mert_embed_waveforms(waves_to_encode, sample_rate=24_000)
            if len(encoded):
                resolved.extend(encoded)

        if not resolved:
            self._report_fallback(
                "_resolve_user_pref_mert_embeddings",
                "no valid preference entries resolved; returning None",
            )
            return None

        ref = np.asarray(resolved, dtype=np.float32).reshape(-1, embed_dim)
        ref /= np.linalg.norm(ref, axis=1, keepdims=True) + 1e-12
        # Remove near-duplicate references so repeated preferences do not overweight one song.
        deduped = self._dedupe_embedding_rows(ref, cosine_threshold=1)
        if deduped.shape[0] < ref.shape[0]:
            dedupe_stats = (int(ref.shape[0]), int(deduped.shape[0]))
            if dedupe_stats not in self._seen_pref_dedupe_stats:
                print(
                    f"[INFO] Deduplicated preference references: "
                    f"{ref.shape[0]} -> {deduped.shape[0]}"
                )
                self._seen_pref_dedupe_stats.add(dedupe_stats)
        return deduped

    @staticmethod
    def _contrastive_unit_map(
        s_pos_scaled: np.ndarray,
        s_neg_scaled: np.ndarray,
        gamma_effective: float,
    ) -> np.ndarray:
        """Map `s_pos - gamma*s_neg` to [0, 1] via a fixed affine transform."""
        gamma_value = float(gamma_effective)
        raw = s_pos_scaled - gamma_value * s_neg_scaled
        # For s_pos_scaled,s_neg_scaled in [0,1], raw is in [-gamma, 1].
        return np.clip((raw + gamma_value) / (1.0 + gamma_value + 1e-12), 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _mean_intra_playlist_similarity(idx: np.ndarray, embs: np.ndarray) -> float:
        """Mean pairwise cosine similarity among selected rows (upper triangle, excluding diagonal)."""
        if idx.size <= 1:
            return 0.0
        subset = embs[idx]
        sim = subset @ subset.T
        tri_i, tri_j = np.triu_indices(sim.shape[0], k=1)
        if tri_i.size == 0:
            return 0.0
        return float(np.mean(sim[tri_i, tri_j]))

    def _compute_preference_components(
        self,
        user_preference_library: list[Any] | None = None,
        disliked_embeddings: np.ndarray | None = None,
        gamma: float | None = None,
        positive_top_k: int = 3,
        negative_top_k: int = 3,
    ) -> dict[str, Any] | None:
        """Compute full-track preference components in MERT space."""
        if self.mert_embeddings is None or len(self.mert_embeddings) == 0:
            self._report_fallback(
                "_compute_preference_components",
                "MERT embeddings are missing/empty; preference components unavailable",
            )
            return None

        library = user_preference_library or self.user_preference_library
        ref_embs = self._resolve_user_pref_mert_embeddings(library)
        if ref_embs is None or len(ref_embs) == 0:
            self._report_fallback(
                "_compute_preference_components",
                "no liked-reference embeddings resolved; preference components unavailable",
            )
            return None

        pos_sim_matrix = self.mert_embeddings @ ref_embs.T
        # Positive signal: how similar each catalog track is to liked references.
        s_pos = self._top_k_mean_similarity(pos_sim_matrix, top_k=positive_top_k)

        embed_dim = int(self.mert_embeddings.shape[1])
        neg_ref_embs: np.ndarray | None = None
        if disliked_embeddings is not None:
            neg_arr = np.asarray(disliked_embeddings, dtype=np.float32)
            if neg_arr.size > 0:
                if neg_arr.ndim == 1:
                    neg_arr = neg_arr.reshape(1, -1)
                if neg_arr.ndim != 2:
                    raise ValueError(
                        "disliked_embeddings must be 1D or 2D, "
                        f"got shape {neg_arr.shape}"
                    )
                if neg_arr.shape[1] != embed_dim:
                    raise ValueError(
                        "disliked_embeddings dim mismatch: "
                        f"expected {embed_dim}, got {neg_arr.shape[1]}"
                    )
                neg_arr = self._normalize_rows(neg_arr)
                neg_ref_embs = self._dedupe_embedding_rows(neg_arr, cosine_threshold=0.9995)

        if neg_ref_embs is None or len(neg_ref_embs) == 0:
            gamma_requested = 1.0 if gamma is None else float(gamma)
            if gamma_requested < 0.0:
                raise ValueError(f"gamma must be >= 0, got {gamma_requested}")
            # Keep this fallback noisy only when a contrastive penalty was requested.
            if gamma_requested > 0.0:
                self._report_fallback(
                    "_compute_preference_components",
                    "no disliked references provided; using gamma=0.0 (no contrastive penalty)",
                )
            gamma_effective = 0.0
            s_neg = np.zeros_like(s_pos, dtype=np.float32)
        else:
            gamma_effective = 1.0 if gamma is None else float(gamma)
            if gamma_effective < 0.0:
                raise ValueError(f"gamma must be >= 0, got {gamma_effective}")
            neg_sim_matrix = self.mert_embeddings @ neg_ref_embs.T
            # Negative signal: similarity to disliked references.
            s_neg = self._top_k_mean_similarity(neg_sim_matrix, top_k=negative_top_k)

        # Contrastive preference score used by downstream normalization modes.
        s_pref_raw = s_pos - float(gamma_effective) * s_neg
        return {
            "s_pos": s_pos.astype(np.float32),
            "s_neg": s_neg.astype(np.float32),
            "s_pref_raw": s_pref_raw.astype(np.float32),
            "gamma_effective": float(gamma_effective),
        }

    def compute_positive_centroid(
        self,
        user_preference_library: list[Any] | None = None,
    ) -> np.ndarray | None:
        """Compute a unit-norm centroid from resolved positive preference embeddings."""
        library = user_preference_library or self.user_preference_library
        ref_embs = self._resolve_user_pref_mert_embeddings(library)
        if ref_embs is None or len(ref_embs) == 0:
            self._report_fallback(
                "compute_positive_centroid",
                "no resolved positive references; centroid unavailable",
            )
            return None
        centroid = np.asarray(np.mean(ref_embs, axis=0), dtype=np.float32)
        return self._l2_normalize(centroid).astype(np.float32)

    def save_positive_centroid_json(
        self,
        out_path: str | Path,
        user_preference_library: list[Any] | None = None,
    ) -> Path:
        """Persist the current positive centroid to JSON for future-query reuse."""
        centroid = self.compute_positive_centroid(user_preference_library=user_preference_library)
        if centroid is None:
            raise RuntimeError("Unable to save centroid: no valid positive references resolved")

        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"centroid": centroid.tolist()}
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @staticmethod
    def load_positive_centroid_json(path: str | Path) -> np.ndarray:
        """Load a previously saved centroid vector from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if "centroid" not in payload:
            raise KeyError("centroid key is missing from centroid JSON")
        centroid = np.asarray(payload["centroid"], dtype=np.float32)
        if centroid.ndim != 1:
            raise ValueError(f"centroid must be 1D, got shape {centroid.shape}")
        norm = float(np.linalg.norm(centroid))
        if norm <= 0.0:
            raise ValueError("centroid vector must have non-zero norm")
        return (centroid / norm).astype(np.float32)

    def compute_preference_proximity_scores(
        self,
        labels: Iterable[str],
        user_preference_library: list[Any] | None = None,
        disliked_embeddings: np.ndarray | None = None,
        gamma: float | None = None,
        positive_top_k: int = 3,
        negative_top_k: int = 3,
    ) -> np.ndarray | None:
        """Compute final preference scores via independent min-max contrastive normalization."""
        labels = list(labels)
        if len(labels) == 0 or self.mert_embeddings is None:
            if len(labels) == 0:
                self._report_fallback(
                    "compute_preference_proximity_scores",
                    "empty label list; returning None",
                )
            if self.mert_embeddings is None:
                self._report_fallback(
                    "compute_preference_proximity_scores",
                    "MERT embeddings unavailable; returning None",
                )
            return None

        pref = self._compute_preference_components(
            user_preference_library=user_preference_library,
            disliked_embeddings=disliked_embeddings,
            gamma=gamma,
            positive_top_k=positive_top_k,
            negative_top_k=negative_top_k,
        )
        if pref is None:
            self._report_fallback(
                "compute_preference_proximity_scores",
                "preference components unavailable; returning None",
            )
            return None
        s_pos = np.asarray(pref["s_pos"], dtype=np.float32)
        s_neg = np.asarray(pref["s_neg"], dtype=np.float32)
        gamma_effective = float(pref["gamma_effective"])
        s_pos_norm = self._minmax(s_pos)
        s_neg_norm = self._minmax(s_neg)
        s_pref_raw = s_pos_norm - gamma_effective * s_neg_norm
        scores = self._minmax(s_pref_raw)

        out = np.zeros((len(labels),), dtype=np.float32)
        for i, label in enumerate(
            tqdm(
                labels,
                total=len(labels),
                desc="Scoring preference proximity",
                unit="track",
                disable=(len(labels) < 200),
            )
        ):
            idx = self._label_to_idx.get(str(label))
            if idx is not None:
                out[i] = scores[idx]
        return out

    def compute_mauve_audio_scores(
        self,
        labels: Iterable[str],
        user_preference_library: list[Any] | None = None,
        disliked_embeddings: np.ndarray | None = None,
        gamma: float | None = None,
        positive_top_k: int = 3,
        negative_top_k: int = 3,
    ) -> np.ndarray | None:
        """Backward-compatible alias of `compute_preference_proximity_scores`."""
        return self.compute_preference_proximity_scores(
            labels=labels,
            user_preference_library=user_preference_library,
            disliked_embeddings=disliked_embeddings,
            gamma=gamma,
            positive_top_k=positive_top_k,
            negative_top_k=negative_top_k,
        )

    def compute_set_mauve_divergence(
        self,
        candidate_indices: Iterable[int],
        reference_library: list[Any] | None = None,
        **mauve_kwargs: Any,
    ) -> dict[str, Any] | None:
        """Compute real MAUVE on MERT feature sets and return both MAUVE and divergence."""
        if self.mert_embeddings is None:
            self._report_fallback(
                "compute_set_mauve_divergence",
                "MERT embeddings unavailable; cannot compute MAUVE divergence",
            )
            return None

        unique_indices: list[int] = []
        seen: set[int] = set()
        for index in candidate_indices:
            i = int(index)
            if i < 0 or i >= len(self.mert_embeddings) or i in seen:
                continue
            unique_indices.append(i)
            seen.add(i)
        if not unique_indices:
            self._report_fallback(
                "compute_set_mauve_divergence",
                "no valid candidate indices; cannot compute MAUVE divergence",
            )
            return None

        ref_embs = self._resolve_user_pref_mert_embeddings(reference_library or self.user_preference_library)
        if ref_embs is None or len(ref_embs) == 0:
            self._report_fallback(
                "compute_set_mauve_divergence",
                "no valid reference embeddings; cannot compute MAUVE divergence",
            )
            return None

        try:
            import mauve  # type: ignore
        except Exception as exc:
            self._report_fallback(
                "compute_set_mauve_divergence",
                f"mauve package unavailable; skipping divergence ({exc})",
            )
            return None

        cand_embs = self.mert_embeddings[np.asarray(unique_indices, dtype=np.int64)]
        result = mauve.compute_mauve(
            p_features=np.asarray(cand_embs, dtype=np.float64),
            q_features=np.asarray(ref_embs, dtype=np.float64),
            verbose=False,
            **mauve_kwargs,
        )
        mauve_value = float(result.mauve)
        return {
            "mauve": mauve_value,
            "mauve_divergence": float(1.0 - mauve_value),
            "candidate_count": int(len(unique_indices)),
            "reference_count": int(len(ref_embs)),
        }

    def _build_query_context(
        self,
        keyword: str,
        alpha: float = 0.7,
        disliked_embeddings: np.ndarray | None = None,
        gamma: float | None = None,
        pref_norm_mode: str = "independent_minmax_then_contrastive",
    ) -> dict[str, Any]:
        """Build independent two-tower score context used by playlist search.

        Input:
        - keyword: text prompt used for CLAP text embedding.
        - alpha: blend factor for semantic-vs-preference late fusion.
        - pref_norm_mode:
          - `independent_minmax_then_contrastive`: min-max each side, contrast, then min-max.
          Legacy aliases are accepted but mapped to the same required sequence.

        Output:
        - dict containing vectors/scalars used downstream:
          `text_emb (D_clap,)`, per-track arrays
          `scaled_s_text (N,)`, `scaled_s_pref (N,)`, and `track_seed_scores (N,)`.
        """
        clap_dtype = next(self.models.clap_model.parameters()).dtype

        with torch.no_grad():
            text_inputs = self.models.clap_processor(text=[keyword], return_tensors="pt", padding=True)
            text_inputs = to_model_device(text_inputs, self.models.device, clap_dtype)
            text_emb = (
                self.models.clap_model.get_text_features(**text_inputs).detach().cpu().float().numpy()[0]
            )

        text_emb = self._l2_normalize(text_emb)
        # Semantic tower: text-to-audio cosine for all tracks.
        s_text = self.clap_embeddings @ text_emb
        scaled_s_text = self._minmax(s_text)

        pref = self._compute_preference_components(
            user_preference_library=self.user_preference_library,
            disliked_embeddings=disliked_embeddings,
            gamma=gamma,
        )
        if pref is None:
            self._report_fallback(
                "_build_query_context",
                "preference components unavailable; using zero preference scores",
            )
            s_pos = np.zeros_like(s_text, dtype=np.float32)
            s_neg = np.zeros_like(s_text, dtype=np.float32)
            gamma_effective = 0.0
        else:
            s_pos = np.asarray(pref["s_pos"], dtype=np.float32)
            s_neg = np.asarray(pref["s_neg"], dtype=np.float32)
            gamma_effective = float(pref["gamma_effective"])

        norm_mode = str(pref_norm_mode).strip().casefold()
        valid_norm_modes = {
            "independent_minmax_then_contrastive",
            "contrastive_then_minmax",
        }
        if norm_mode not in valid_norm_modes:
            raise ValueError(
                "pref_norm_mode must be one of "
                "'contrastive_then_minmax' or 'independent_minmax_then_contrastive', "
                f"got {pref_norm_mode!r}"
            )
        if norm_mode != "independent_minmax_then_contrastive":
            self._report_fallback(
                "_build_query_context",
                "legacy pref_norm_mode requested; enforcing independent min-max contrastive sequence",
            )

        s_pos_norm = self._minmax(s_pos)
        s_neg_norm = self._minmax(s_neg)
        s_pref_raw = s_pos_norm - float(gamma_effective) * s_neg_norm
        scaled_s_pref = self._minmax(s_pref_raw)

        alpha = float(alpha)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        # Final seed score is a late-fusion blend of semantic and preference towers.
        track_seed_scores = alpha * scaled_s_text + (1.0 - alpha) * scaled_s_pref

        return {
            "text_emb": text_emb,
            "alpha": alpha,
            "raw_s_text": s_text.astype(np.float32),
            "s_text": scaled_s_text.astype(np.float32),
            "scaled_s_text": scaled_s_text.astype(np.float32),
            "scaled_s_pref": scaled_s_pref,
            "s_pos_norm": s_pos_norm.astype(np.float32),
            "s_neg_norm": s_neg_norm.astype(np.float32),
            "s_pref_raw": s_pref_raw.astype(np.float32),
            "track_seed_scores": track_seed_scores,
            "pref_norm_mode": norm_mode,
            "gamma_effective": gamma_effective,
        }

    def _playlist_score_components(
        self,
        indices: list[int],
        ctx: dict[str, Any],
        diversity_weight: float = 0.0,
        item_diversity_penalties: dict[int, float] | None = None,
    ) -> dict[str, float]:
        """Score one candidate playlist from selected track indices.

        Input:
        - indices: list of track row indices length `K`.
        - ctx: query context dict from `_build_query_context`.
        - diversity_weight: penalty multiplier for MMR-style diversity penalties.
        - item_diversity_penalties: optional per-item penalties from greedy selection.

        Output:
        - dict of scalar float metrics:
          `playlist_score`, `retrieval_score`, `clap_score`, `mert_score`,
          `preference_score`, `mauve_score` (compat alias), `diversity_penalty`.
        """
        idx = np.asarray(indices, dtype=np.int64)

        clap_score = float(np.mean(ctx["s_text"][idx]))
        mert_score = float(np.mean(ctx["scaled_s_pref"][idx]))
        # Retrieval score is playlist-level mean over selected tracks.
        retrieval_score = float(np.mean(ctx["track_seed_scores"][idx]))
        diversity_penalty = 0.0
        if item_diversity_penalties is not None and idx.size > 0:
            penalties = [
                float(item_diversity_penalties.get(int(i), 0.0))
                for i in idx.tolist()
            ]
            diversity_penalty = float(np.mean(penalties)) if penalties else 0.0
        elif diversity_weight > 0.0 and self.mert_embeddings is not None and idx.size > 1:
            # Backward-compat fallback when per-item penalties are unavailable.
            diversity_penalty = self._mean_intra_playlist_similarity(idx, self.mert_embeddings)
        playlist_score = retrieval_score - float(diversity_weight) * float(diversity_penalty)

        return {
            "playlist_score": float(playlist_score),
            "retrieval_score": float(retrieval_score),
            "clap_score": float(clap_score),
            "mert_score": float(mert_score),
            "preference_score": float(mert_score),
            "mauve_score": float(mert_score),
            "diversity_penalty": float(diversity_penalty),
        }

    def query_best_playlists(
        self,
        keyword: str,
        num_playlists: int = 3,
        playlist_size: int = 5,
        candidate_pool_size: int = 120,
        alpha: float = 0.7,
        mode: str | None = None,
        prf_k: int | None = None,
        temperature: float | None = None,
        clap_weight: float | None = None,
        mauve_weight: float | None = None,
        disliked_library: list[Any] | None = None,
        gamma: float | None = None,
        disliked_embeddings: np.ndarray | None = None,
        diversity_weight: float = 0.15,
        entropy_sigma: float = 0.01,
        pref_norm_mode: str = "independent_minmax_then_contrastive",
    ) -> list[dict[str, Any]]:
        """Generate top playlists by greedily optimizing combined retrieval/diversity score.

        Input:
        - keyword: text query string.
        - num_playlists: max number of playlists to return.
        - playlist_size: number of tracks per playlist.
        - candidate_pool_size: top seed pool size considered for greedy assembly.
        - alpha: blend factor for semantic-vs-preference late fusion.
        - mode/prf_k/temperature/clap_weight/mauve_weight: accepted for backward compatibility and ignored.
        - disliked_library: optional disliked references in heterogeneous format (same schema as likes).
        - disliked_embeddings: optional matrix of disliked MERT vectors `(R_neg, D_mert)` for inference-time DPO.
        - gamma: contrastive penalty weight in `S_pref = S_pos - gamma * S_neg`.
          If disliked refs are missing/empty, gamma auto-defaults to `0.0`.
        - diversity_weight: global redundancy penalty multiplier used in both search and final score.
        - entropy_sigma: stddev of Gaussian exploration noise added during greedy candidate scoring.
        - pref_norm_mode:
          - `independent_minmax_then_contrastive` required path.
          Legacy aliases are accepted and mapped to the same behavior.

        Output:
        - list of playlist dicts length `<= num_playlists`; each dict includes score scalars and:
          `items`: list length `playlist_size` with `index` (int), `label` (str),
          `retrieval_score` (float), and per-step `diversity_penalty` (float).
          Duplicate songs (by normalized label) are filtered both within and across playlists.
        """
        if len(self.labels) == 0:
            self._report_fallback(
                "query_best_playlists",
                "label library is empty; returning no playlists",
            )
            return []
        # Backward-compatibility no-ops: legacy sequential/warping params are intentionally unused.
        _ = (mode, prf_k, temperature, clap_weight, mauve_weight)

        neg_ref_embs = disliked_embeddings
        if neg_ref_embs is None and disliked_library:
            neg_ref_embs = self._resolve_user_pref_mert_embeddings(disliked_library)
            if neg_ref_embs is None or len(neg_ref_embs) == 0:
                self._report_fallback(
                    "query_best_playlists",
                    "disliked library resolved to no embeddings; running without disliked penalty",
                )

        def song_key_for_idx(index: int) -> str:
            """Return the normalized deduplication key for a song index."""
            key = self._song_key(self.labels[index])
            return key if key else f"idx:{index}"

        ctx = self._build_query_context(
            keyword=keyword,
            alpha=alpha,
            disliked_embeddings=neg_ref_embs,
            gamma=gamma,
            pref_norm_mode=pref_norm_mode,
        )

        pool_n = min(candidate_pool_size, len(self.labels))
        if pool_n <= 0:
            self._report_fallback(
                "query_best_playlists",
                "candidate pool is empty after sizing; returning no playlists",
            )
            return []

        candidate_idx = np.argpartition(-ctx["track_seed_scores"], pool_n - 1)[:pool_n]
        candidate_idx = candidate_idx[np.argsort(-ctx["track_seed_scores"][candidate_idx])]
        candidate_idx = [int(i) for i in candidate_idx]

        # Keep only one candidate per normalized label (highest-scoring one due sorted order).
        deduped_candidates: list[int] = []
        seen_candidate_keys: set[str] = set()
        for i in candidate_idx:
            key = song_key_for_idx(i)
            if key in seen_candidate_keys:
                continue
            seen_candidate_keys.add(key)
            deduped_candidates.append(i)
        candidate_idx = deduped_candidates

        playlists: list[dict[str, Any]] = []
        used_song_keys: set[str] = set()

        for _ in range(num_playlists):
            available = [i for i in candidate_idx if song_key_for_idx(i) not in used_song_keys]
            if len(available) < playlist_size:
                self._report_fallback(
                    "query_best_playlists",
                    "insufficient unique candidates to form another full playlist; returning partial result",
                )
                break

            current = [available[0]]
            current_song_keys = {song_key_for_idx(available[0])}
            item_retrieval_scores: dict[int, float] = {
                int(available[0]): float(ctx["track_seed_scores"][available[0]])
            }
            item_diversity_penalties: dict[int, float] = {int(available[0]): 0.0}
            while len(current) < playlist_size:
                best_next = None
                best_next_score = float("-inf")
                best_next_penalty = 0.0

                for i in available:
                    key = song_key_for_idx(i)
                    if i in current or key in current_song_keys:
                        continue
                    mmr_penalty = 0.0
                    if diversity_weight > 0.0 and self.mert_embeddings is not None and len(current) > 0:
                        selected_idx = np.asarray(current, dtype=np.int64)
                        mmr_penalty = float(np.max(self.mert_embeddings[selected_idx] @ self.mert_embeddings[i]))

                    # Greedy MMR objective: fused retrieval minus max-sim diversity penalty.
                    trial_score = float(ctx["track_seed_scores"][i]) - float(diversity_weight) * mmr_penalty
                    if entropy_sigma > 0.0:
                        # Small Gaussian noise encourages exploration among close-scoring candidates.
                        trial_score += float(np.random.normal(loc=0.0, scale=float(entropy_sigma)))
                    if trial_score > best_next_score:
                        best_next_score = trial_score
                        best_next = i
                        best_next_penalty = mmr_penalty

                if best_next is None:
                    self._report_fallback(
                        "query_best_playlists",
                        "greedy expansion stalled before target size; stopping playlist construction",
                    )
                    break
                current.append(best_next)
                current_song_keys.add(song_key_for_idx(best_next))
                item_retrieval_scores[int(best_next)] = float(ctx["track_seed_scores"][best_next])
                item_diversity_penalties[int(best_next)] = float(best_next_penalty)

            if len(current) < playlist_size:
                self._report_fallback(
                    "query_best_playlists",
                    "current playlist could not reach requested size; stopping further playlist generation",
                )
                break

            comp = self._playlist_score_components(
                current,
                ctx,
                diversity_weight=diversity_weight,
                item_diversity_penalties=item_diversity_penalties,
            )
            playlists.append(
                {
                    "playlist_score": comp["playlist_score"],
                    "retrieval_score": comp["retrieval_score"],
                    "clap_score": comp["clap_score"],
                    "mert_score": comp["mert_score"],
                    "preference_score": comp["preference_score"],
                    "mauve_score": comp["mauve_score"],
                    "diversity_penalty": comp["diversity_penalty"],
                    "items": [
                        {
                            "index": int(i),
                            "label": self.labels[i],
                            "retrieval_score": float(item_retrieval_scores[int(i)]),
                            "diversity_penalty": float(item_diversity_penalties[int(i)]),
                            "selection_score": (
                                float(item_retrieval_scores[int(i)])
                                - float(diversity_weight) * float(item_diversity_penalties[int(i)])
                            ),
                            # Backward-compatible alias.
                            "seed_score": float(item_retrieval_scores[int(i)]),
                        }
                        for i in current
                    ],
                }
            )
            used_song_keys.update(current_song_keys)

        playlists.sort(key=lambda p: p["playlist_score"], reverse=True)
        return playlists
