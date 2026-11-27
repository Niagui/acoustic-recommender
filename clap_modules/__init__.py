"""Modularized CLAP/MERT playlist pipeline extracted from clap.ipynb."""

from .audio import collate_decode, decode_example_audio, process_audio, process_file_audio, safe_filename
from .export import export_playlists
from .indexing import (
    embed_musiccaps,
    load_musiccaps_data,
    split_songs_and_build_clap_index,
)
from .models import CLAP_MODEL_ID, MERT_MODEL_ID, ModelBundle, detect_device, load_models
from .retrieval import PlaylistEngine
from .user_history import build_user_history_from_keyword
from .user_history_musiccaps import (
    build_musiccaps_history_from_embeddings,
    build_user_history_from_keyword_musiccaps,
)

__all__ = [
    "CLAP_MODEL_ID",
    "MERT_MODEL_ID",
    "ModelBundle",
    "PlaylistEngine",
    "collate_decode",
    "decode_example_audio",
    "detect_device",
    "embed_musiccaps",
    "export_playlists",
    "load_models",
    "load_musiccaps_data",
    "process_audio",
    "process_file_audio",
    "safe_filename",
    "split_songs_and_build_clap_index",
    "build_user_history_from_keyword",
    "build_musiccaps_history_from_embeddings",
    "build_user_history_from_keyword_musiccaps",
]
