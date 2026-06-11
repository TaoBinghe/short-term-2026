"""Dataset utilities for AG News."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader, Dataset

from modules.tokenizer import Vocabulary, WordTokenizer


AGNEWS_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


class TextClassificationDataset(Dataset):
    """PyTorch dataset wrapping tokenized text samples."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: WordTokenizer,
        vocab: Vocabulary,
        max_length: int,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        input_ids = self.tokenizer.encode(
            self.texts[index],
            vocab=self.vocab,
            max_length=self.max_length,
        )
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }


@dataclass(frozen=True)
class DataBundle:
    train_loader: DataLoader
    valid_loader: DataLoader
    test_loader: DataLoader
    vocab: Vocabulary
    labels: list[str]


def load_agnews_splits(dataset_name: str, valid_ratio: float, seed: int) -> DatasetDict:
    raw = load_dataset(dataset_name)
    train_valid = raw["train"].train_test_split(
        test_size=valid_ratio,
        stratify_by_column="label",
        seed=seed,
    )
    return DatasetDict(
        {
            "train": train_valid["train"],
            "valid": train_valid["test"],
            "test": raw["test"],
        }
    )


def build_dataloaders(config: Dict) -> DataBundle:
    data_config = config["data"]
    train_config = config["train"]

    tokenizer = WordTokenizer()
    splits = load_agnews_splits(
        dataset_name=data_config["dataset_name"],
        valid_ratio=data_config["valid_ratio"],
        seed=train_config["seed"],
    )
    vocab = tokenizer.build_vocab(
        texts=splits["train"]["text"],
        min_freq=data_config["min_freq"],
    )

    datasets = {
        split: TextClassificationDataset(
            texts=list(splits[split]["text"]),
            labels=list(splits[split]["label"]),
            tokenizer=tokenizer,
            vocab=vocab,
            max_length=data_config["max_length"],
        )
        for split in ("train", "valid", "test")
    }

    train_loader = DataLoader(
        datasets["train"],
        batch_size=data_config["batch_size"],
        shuffle=True,
        num_workers=data_config.get("num_workers", 0),
    )
    valid_loader = DataLoader(
        datasets["valid"],
        batch_size=data_config["batch_size"],
        shuffle=False,
        num_workers=data_config.get("num_workers", 0),
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=data_config["batch_size"],
        shuffle=False,
        num_workers=data_config.get("num_workers", 0),
    )

    return DataBundle(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        vocab=vocab,
        labels=AGNEWS_LABELS,
    )
