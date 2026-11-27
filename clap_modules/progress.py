from __future__ import annotations

from typing import Iterable, TypeVar

T = TypeVar("T")

try:
    from tqdm.auto import tqdm as _tqdm
except Exception:

    def _tqdm(iterable: Iterable[T], *args: object, **kwargs: object) -> Iterable[T]:
        """Fallback progress wrapper that returns the original iterable unchanged."""
        return iterable


def tqdm(iterable: Iterable[T], *args: object, **kwargs: object) -> Iterable[T]:
    """Return a tqdm-wrapped iterable when available, else passthrough."""
    return _tqdm(iterable, *args, **kwargs)
