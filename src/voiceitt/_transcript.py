"""Builds full interim text from the server's partial results.

In ``partial_recognition`` the ``text`` field carries only the words that became stable since the
previous partial of the same segment, and ``unstable_text`` the tail that may still change.
"""

from __future__ import annotations


def join_words(left: str, right: str) -> str:
    """Join two text fragments with a single space."""
    left = left.strip()
    right = right.strip()
    if not left:
        return right
    if not right:
        return left
    return f"{left} {right}"


class SegmentAssembler:
    """Tracks stable text per open segment."""

    def __init__(self) -> None:
        self._stable: dict[int, str] = {}

    def partial(self, segment: int, text: str | None, unstable: str | None) -> tuple[str, str]:
        """Record a partial result.

        Returns:
            ``(stable_text, unstable_text)`` for the segment so far.
        """
        stable = join_words(self._stable.get(segment, ""), text or "")
        self._stable[segment] = stable
        return stable, (unstable or "").strip()

    def close(self, segment: int) -> None:
        """Forget a segment once its final arrived."""
        self._stable.pop(segment, None)

    def has_text(self, segment: int) -> bool:
        """Whether any stable text was seen for the segment."""
        return bool(self._stable.get(segment))
