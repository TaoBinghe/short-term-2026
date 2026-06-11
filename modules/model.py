"""CNN-BiLSTM models for AG News classification."""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


class CNNBiLSTMEncoder(nn.Module):
    """Shared embedding, CNN and BiLSTM encoder."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        conv_channels: int,
        kernel_sizes: Iterable[int],
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        pad_idx: int = 0,
        embedding_weights: torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        if embedding_weights is not None:
            if embedding_weights.shape != (vocab_size, embed_dim):
                raise ValueError(
                    "embedding_weights shape must be "
                    f"({vocab_size}, {embed_dim}), got {tuple(embedding_weights.shape)}"
                )
            self.embedding = nn.Embedding.from_pretrained(
                embeddings=embedding_weights,
                freeze=freeze_embeddings,
                padding_idx=pad_idx,
            )
        else:
            self.embedding = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=embed_dim,
                padding_idx=pad_idx,
            )
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=embed_dim,
                    out_channels=conv_channels,
                    kernel_size=kernel_size,
                    padding=0,
                )
                for kernel_size in kernel_sizes
            ]
        )
        lstm_input_dim = conv_channels * len(self.convs)
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_dim = hidden_dim * 2

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        conv_input = embedded.transpose(1, 2)
        conv_outputs = []
        for conv in self.convs:
            kernel_size = conv.kernel_size[0]
            total_padding = kernel_size - 1
            left_padding = total_padding // 2
            right_padding = total_padding - left_padding
            padded_input = F.pad(conv_input, (left_padding, right_padding))
            conv_outputs.append(torch.relu(conv(padded_input)).transpose(1, 2))
        features = torch.cat(conv_outputs, dim=-1)
        lstm_output, _ = self.lstm(features)
        return lstm_output


class AttentionPooling(nn.Module):
    """Additive attention pooling over sequence features."""

    def __init__(self, input_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1, bias=False),
        )

    def forward(
        self,
        sequence_output: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scores = self.scorer(sequence_output).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        attention_weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = torch.sum(sequence_output * attention_weights, dim=1)
        return pooled


class MaskedMaxPooling(nn.Module):
    """Max pooling over sequence features with padding positions masked out."""

    def forward(
        self,
        sequence_output: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is None:
            return torch.max(sequence_output, dim=1).values

        masked_output = sequence_output.masked_fill(
            ~mask.unsqueeze(-1),
            torch.finfo(sequence_output.dtype).min,
        )
        return torch.max(masked_output, dim=1).values


class CNNBiLSTM(nn.Module):
    """CNN-BiLSTM baseline with max pooling."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        conv_channels: int,
        kernel_sizes: Iterable[int],
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_classes: int,
        pad_idx: int = 0,
        embedding_weights: torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = CNNBiLSTMEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            conv_channels=conv_channels,
            kernel_sizes=kernel_sizes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
            embedding_weights=embedding_weights,
            freeze_embeddings=freeze_embeddings,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.output_dim, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        lstm_output = self.encoder(input_ids)
        pooled = torch.max(lstm_output, dim=1).values
        logits = self.classifier(self.dropout(pooled))
        return logits


class CNNBiLSTMAttention(nn.Module):
    """CNN-BiLSTM with additive attention pooling."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        conv_channels: int,
        kernel_sizes: Iterable[int],
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_classes: int,
        attention_dim: int,
        pad_idx: int = 0,
        embedding_weights: torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = CNNBiLSTMEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            conv_channels=conv_channels,
            kernel_sizes=kernel_sizes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
            embedding_weights=embedding_weights,
            freeze_embeddings=freeze_embeddings,
        )
        self.attention = AttentionPooling(
            input_dim=self.encoder.output_dim,
            attention_dim=attention_dim,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.output_dim, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = input_ids.ne(self.pad_idx)
        lstm_output = self.encoder(input_ids)
        pooled = self.attention(lstm_output, mask=mask)
        logits = self.classifier(self.dropout(pooled))
        return logits


class CNNBiLSTMAttentionMax(nn.Module):
    """CNN-BiLSTM with attention pooling and masked max pooling concatenated."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        conv_channels: int,
        kernel_sizes: Iterable[int],
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_classes: int,
        attention_dim: int,
        pad_idx: int = 0,
        embedding_weights: torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = CNNBiLSTMEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            conv_channels=conv_channels,
            kernel_sizes=kernel_sizes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
            embedding_weights=embedding_weights,
            freeze_embeddings=freeze_embeddings,
        )
        self.attention = AttentionPooling(
            input_dim=self.encoder.output_dim,
            attention_dim=attention_dim,
        )
        self.max_pooling = MaskedMaxPooling()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.output_dim * 2, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = input_ids.ne(self.pad_idx)
        lstm_output = self.encoder(input_ids)
        attention_pooled = self.attention(lstm_output, mask=mask)
        max_pooled = self.max_pooling(lstm_output, mask=mask)
        pooled = torch.cat([attention_pooled, max_pooled], dim=-1)
        logits = self.classifier(self.dropout(pooled))
        return logits
