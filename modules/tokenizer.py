"""A lightweight word-level tokenizer and vocabulary builder."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Sequence


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


@dataclass(frozen=True)
class Vocabulary:
    token_to_id: dict[str, int]
    id_to_token: list[str]
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.unk_token]

    def __len__(self) -> int:
        return len(self.id_to_token)


class WordTokenizer:
    """Word-level tokenizer used by the CNN-BiLSTM baseline."""

    def __init__(self, lower: bool = True) -> None:
        self.lower = lower

    def tokenize(self, text: str) -> list[str]:
        if self.lower:
            text = text.lower()
        return TOKEN_PATTERN.findall(text)

    def build_vocab(
        self,
        texts: Iterable[str],
        min_freq: int = 2,
        specials: Sequence[str] = ("<pad>", "<unk>"),
    ) -> Vocabulary:
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(self.tokenize(text))

        id_to_token = list(specials)
        token_to_id = {token: idx for idx, token in enumerate(id_to_token)}

        for token, freq in counter.most_common():
            if freq < min_freq or token in token_to_id:
                continue
            token_to_id[token] = len(id_to_token)
            id_to_token.append(token)

        return Vocabulary(token_to_id=token_to_id, id_to_token=id_to_token)

    def encode(self, text: str, vocab: Vocabulary, max_length: int) -> list[int]:
        token_ids = [
            vocab.token_to_id.get(token, vocab.unk_id)
            for token in self.tokenize(text)
        ]
        token_ids = token_ids[:max_length]
        padding = max_length - len(token_ids)
        if padding > 0:
            token_ids.extend([vocab.pad_id] * padding)
        return token_ids
