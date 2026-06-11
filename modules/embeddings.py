"""Pretrained embedding utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from modules.tokenizer import Vocabulary


@dataclass(frozen=True)
class EmbeddingLoadResult:
    weights: torch.Tensor
    matched_tokens: int
    total_tokens: int
    path: Path

    @property
    def coverage(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.matched_tokens / self.total_tokens


def load_glove_embeddings(
    vocab: Vocabulary,
    path: str | Path,
    embedding_dim: int,
    pad_id: int,
    random_scale: float = 0.05,
) -> EmbeddingLoadResult:
    """Build an embedding matrix aligned with the project's vocabulary."""

    glove_path = Path(path)
    if not glove_path.exists():
        raise FileNotFoundError(
            f"GloVe file not found: {glove_path}. "
            "Run scripts/download_glove.py or place the file manually."
        )

    weights = torch.empty(len(vocab), embedding_dim)
    weights.uniform_(-random_scale, random_scale)
    weights[pad_id].zero_()

    token_to_id = vocab.token_to_id
    matched_tokens = 0

    with glove_path.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.rstrip().split(" ")
            if len(parts) != embedding_dim + 1:
                continue

            token = parts[0]
            token_id = token_to_id.get(token)
            if token_id is None:
                continue

            vector = torch.tensor([float(value) for value in parts[1:]], dtype=torch.float)
            weights[token_id] = vector
            matched_tokens += 1

    weights[pad_id].zero_()
    return EmbeddingLoadResult(
        weights=weights,
        matched_tokens=matched_tokens,
        total_tokens=len(vocab),
        path=glove_path,
    )
