from __future__ import annotations

import os
from pathlib import Path

# Single source of truth for data/output locations across scripts and modules.
# Paths are relative to the repo root; run scripts from there.

# Input datasets.
DATA_DIR = Path("data")
SONGS_DIR = DATA_DIR / "songs"
MUSICCAPS_CACHE_DIR = DATA_DIR / "musiccaps_cache"
MUSICCAPS_AUDIO_DIR = MUSICCAPS_CACHE_DIR / "audio"

# Generated artifacts.
OUTPUTS_DIR = Path("outputs")
INDEX_DIR = OUTPUTS_DIR / "indexes"
AUDIO_INDEX_PATH = INDEX_DIR / "audio_index.npz"
MUSICCAPS_MERT_INDEX_PATH = INDEX_DIR / "musiccaps_mert_index.npz"
GENRE_SPLIT_DIR = OUTPUTS_DIR / "genre_split"
SONGS_MERT_INDEX_PATH = GENRE_SPLIT_DIR / "songs_embed_mert.npz"
PLAYLISTS_DIR = OUTPUTS_DIR / "playlists"
USER_HISTORY_DIR = OUTPUTS_DIR / "user_history"
USER_HISTORY_GTZAN_DIR = USER_HISTORY_DIR / "gtzan"
USER_HISTORY_MUSICCAPS_DIR = USER_HISTORY_DIR / "musiccaps"
USER_HISTORY_MUSICPREFS_DIR = USER_HISTORY_DIR / "musicprefs"

# Evaluation results (tracked in git).
RESULTS_DIR = Path("results")

# Active user-history folder. Override with environment variable USER_HISTORY_FOLDER if needed.
USER_HISTORY_FOLDER = Path(
    os.environ.get("USER_HISTORY_FOLDER", str(USER_HISTORY_MUSICCAPS_DIR / "user_history_musiccaps_jazz"))
)

# Default disliked-reference library folder used for contrastive preference controls.
# Override with environment variable DISLIKED_REFERENCE_FOLDER if needed.
DISLIKED_REFERENCE_FOLDER = Path(
    os.environ.get(
        "DISLIKED_REFERENCE_FOLDER",
        str(USER_HISTORY_MUSICCAPS_DIR / "disliked_reference_musiccaps_country_10"),
    )
)

POSITIVE_CENTROID_JSON = USER_HISTORY_FOLDER / "positive_centroid.json"
