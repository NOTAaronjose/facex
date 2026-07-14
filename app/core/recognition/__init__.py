"""Identity recognition and matching."""

from app.core.recognition.identity_matcher import (
    IdentityMatcher,
    InMemoryEmbeddingStore,
    MatchThresholds,
)
from app.core.recognition.similarity import cosine_similarity, l2_normalise

__all__ = [
    "IdentityMatcher",
    "InMemoryEmbeddingStore",
    "MatchThresholds",
    "cosine_similarity",
    "l2_normalise",
]
