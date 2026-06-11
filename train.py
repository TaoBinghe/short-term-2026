"""Training and evaluation routines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm

from modules.embeddings import load_glove_embeddings
from modules.model import CNNBiLSTM, CNNBiLSTMAttention, CNNBiLSTMAttentionMax
from utils.logger import setup_logger
from utils.metrics import compute_metrics
from utils.seed import set_seed


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def build_model(
    config: dict[str, Any],
    vocab_size: int,
    embedding_weights: torch.Tensor | None = None,
) -> nn.Module:
    model_config = dict(config["model"])
    model_config["vocab_size"] = vocab_size
    model_name = model_config.pop("name", "cnn_bilstm")
    embedding_config = config.get("embeddings", {})
    model_config["embedding_weights"] = embedding_weights
    model_config["freeze_embeddings"] = bool(embedding_config.get("freeze", False))

    if model_name == "cnn_bilstm":
        model_config.pop("attention_dim", None)
        return CNNBiLSTM(**model_config)
    if model_name == "cnn_bilstm_attention":
        return CNNBiLSTMAttention(**model_config)
    if model_name == "cnn_bilstm_attention_max":
        return CNNBiLSTMAttentionMax(**model_config)

    raise ValueError(
        "Unsupported model.name: "
        f"{model_name}. Expected 'cnn_bilstm', 'cnn_bilstm_attention', "
        "or 'cnn_bilstm_attention_max'."
    )


def build_embedding_weights(
    config: dict[str, Any],
    vocab: Any,
    logger: Any,
) -> torch.Tensor | None:
    embedding_config = config.get("embeddings", {})
    if not embedding_config.get("enabled", False):
        return None

    embedding_type = embedding_config.get("type", "glove")
    if embedding_type != "glove":
        raise ValueError(f"Unsupported embeddings.type: {embedding_type}")

    result = load_glove_embeddings(
        vocab=vocab,
        path=embedding_config["path"],
        embedding_dim=config["model"]["embed_dim"],
        pad_id=vocab.pad_id,
        random_scale=embedding_config.get("random_scale", 0.05),
    )
    logger.info(
        "Loaded GloVe embeddings from %s | matched=%d/%d | coverage=%.2f%% | freeze=%s",
        result.path,
        result.matched_tokens,
        result.total_tokens,
        result.coverage * 100,
        embedding_config.get("freeze", False),
    )
    return result.weights


def train_one_epoch(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for batch in tqdm(data_loader, desc="train", leave=False):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    return total_loss / len(data_loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    target_names: list[str],
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []

    for batch in tqdm(data_loader, desc="eval", leave=False):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(dim=-1).cpu().tolist())

    metrics = compute_metrics(y_true, y_pred, target_names=target_names)
    metrics["loss"] = total_loss / len(data_loader.dataset)
    return metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    config: dict[str, Any],
    vocab: Any,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "vocab": {
                "token_to_id": vocab.token_to_id,
                "id_to_token": vocab.id_to_token,
            },
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=device)


def run_train(config: dict[str, Any]) -> None:
    from modules.dataset import build_dataloaders

    set_seed(config["train"]["seed"])
    logger = setup_logger(config["train"]["output_dir"])
    device = resolve_device(config["train"]["device"])

    logger.info("Loading AG News data")
    data = build_dataloaders(config)
    embedding_weights = build_embedding_weights(config, data.vocab, logger)
    model = build_model(
        config,
        vocab_size=len(data.vocab),
        embedding_weights=embedding_weights,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"],
    )

    best_macro_f1 = -1.0
    epochs_without_improvement = 0
    checkpoint_path = Path(config["train"]["save_dir"]) / "best.pt"
    early_config = config["train"].get("early_stopping", {})
    early_enabled = bool(early_config.get("enabled", False))
    patience = int(early_config.get("patience", 3))
    min_delta = float(early_config.get("min_delta", 0.0))

    logger.info("Start training on %s", device)
    logger.info("Model: %s", config["model"].get("name", "cnn_bilstm"))
    for epoch in range(1, config["train"]["epochs"] + 1):
        train_loss = train_one_epoch(
            model=model,
            data_loader=data.train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        valid_metrics = evaluate(
            model=model,
            data_loader=data.valid_loader,
            criterion=criterion,
            device=device,
            target_names=data.labels,
        )

        logger.info(
            "Epoch %d/%d | train_loss=%.4f | valid_loss=%.4f | "
            "valid_acc=%.4f | valid_macro_f1=%.4f",
            epoch,
            config["train"]["epochs"],
            train_loss,
            valid_metrics["loss"],
            valid_metrics["accuracy"],
            valid_metrics["macro_f1"],
        )

        if valid_metrics["macro_f1"] > best_macro_f1 + min_delta:
            best_macro_f1 = valid_metrics["macro_f1"]
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model=model,
                config=config,
                vocab=data.vocab,
                metrics=valid_metrics,
            )
            logger.info("Saved best checkpoint to %s", checkpoint_path)
        else:
            epochs_without_improvement += 1
            if early_enabled:
                logger.info(
                    "Early stopping counter: %d/%d",
                    epochs_without_improvement,
                    patience,
                )

        if early_enabled and epochs_without_improvement >= patience:
            logger.info(
                "Early stopping triggered at epoch %d. Best valid_macro_f1=%.4f",
                epoch,
                best_macro_f1,
            )
            break

    logger.info("Evaluating best checkpoint on test set")
    checkpoint = load_checkpoint(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(
        model=model,
        data_loader=data.test_loader,
        criterion=criterion,
        device=device,
        target_names=data.labels,
    )
    logger.info(
        "Test | loss=%.4f | accuracy=%.4f | macro_f1=%.4f",
        test_metrics["loss"],
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
    )
    logger.info("Classification report:\n%s", test_metrics["report"])


def run_test(config: dict[str, Any], checkpoint: str | Path) -> None:
    from modules.dataset import build_dataloaders

    set_seed(config["train"]["seed"])
    logger = setup_logger(config["train"]["output_dir"])
    device = resolve_device(config["train"]["device"])

    data = build_dataloaders(config)
    model = build_model(config, vocab_size=len(data.vocab)).to(device)
    saved = load_checkpoint(checkpoint, device)
    model.load_state_dict(saved["model_state_dict"])

    criterion = nn.CrossEntropyLoss()
    test_metrics = evaluate(
        model=model,
        data_loader=data.test_loader,
        criterion=criterion,
        device=device,
        target_names=data.labels,
    )
    logger.info(
        "Test | loss=%.4f | accuracy=%.4f | macro_f1=%.4f",
        test_metrics["loss"],
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
    )
    logger.info("Classification report:\n%s", test_metrics["report"])
