"""Small local web demo for AG News prediction."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch

from modules.dataset import AGNEWS_LABELS
from modules.tokenizer import Vocabulary, WordTokenizer
from train import build_model, resolve_device


BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ModelOption:
    key: str
    name: str
    checkpoint: Path


MODEL_OPTIONS = {
    "baseline": ModelOption(
        key="baseline",
        name="CNN-BiLSTM",
        checkpoint=Path("checkpoints/baseline/best.pt"),
    ),
    "best": ModelOption(
        key="best",
        name="Attention+GloVe",
        checkpoint=Path("checkpoints/glove_attention/best.pt"),
    ),
}


@dataclass
class LoadedModel:
    option: ModelOption
    model: torch.nn.Module
    vocab: Vocabulary
    tokenizer: WordTokenizer
    max_length: int


class Predictor:
    def __init__(self, device_name: str) -> None:
        self.device = resolve_device(device_name)
        self._models: dict[str, LoadedModel] = {}

    def predict(self, model_key: str, text: str) -> dict[str, Any]:
        if model_key not in MODEL_OPTIONS:
            raise ValueError("未知模型")

        text = text.strip()
        if not text:
            raise ValueError("请输入新闻文本")

        loaded = self._load_model(model_key)
        tokens = loaded.tokenizer.tokenize(text)
        if not tokens:
            raise ValueError("未识别到英文词")

        input_ids = loaded.tokenizer.encode(
            text=text,
            vocab=loaded.vocab,
            max_length=loaded.max_length,
        )
        batch = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = loaded.model(batch)
            probabilities = torch.softmax(logits, dim=-1).squeeze(0)
            confidence, predicted_id = torch.max(probabilities, dim=-1)

        label = AGNEWS_LABELS[int(predicted_id.item())]
        return {
            "model": loaded.option.name,
            "label": label,
            "confidence": round(float(confidence.item()), 4),
        }

    def _load_model(self, model_key: str) -> LoadedModel:
        if model_key in self._models:
            return self._models[model_key]

        option = MODEL_OPTIONS[model_key]
        checkpoint_path = BASE_DIR / option.checkpoint
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = load_checkpoint(checkpoint_path, self.device)
        vocab_data = checkpoint["vocab"]
        vocab = Vocabulary(
            token_to_id=dict(vocab_data["token_to_id"]),
            id_to_token=list(vocab_data["id_to_token"]),
        )

        model = build_model(
            config=checkpoint["config"],
            vocab_size=len(vocab),
        ).to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        loaded = LoadedModel(
            option=option,
            model=model,
            vocab=vocab,
            tokenizer=WordTokenizer(),
            max_length=int(checkpoint["config"]["data"]["max_length"]),
        )
        self._models[model_key] = loaded
        return loaded


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def render_page() -> bytes:
    model_options = "\n".join(
        (
            f'<option value="{option.key}">{option.name}</option>'
            for option in MODEL_OPTIONS.values()
        )
    )
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>新闻分类演示</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #17202a;
      --muted: #667085;
      --border: #d8dee8;
      --accent: #2563eb;
      --accent-dark: #1d4ed8;
    }}

    * {{
      box-sizing: border-box;
    }}

    body {{
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif;
      letter-spacing: 0;
    }}

    main {{
      width: min(760px, calc(100% - 32px));
      margin: 56px auto;
    }}

    h1 {{
      margin: 0 0 20px;
      font-size: 28px;
      font-weight: 700;
    }}

    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 20px;
      box-shadow: 0 14px 36px rgba(15, 23, 42, 0.08);
    }}

    label {{
      display: block;
      margin-bottom: 8px;
      color: var(--muted);
      font-size: 14px;
    }}

    textarea,
    select {{
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fff;
      color: var(--text);
      font: inherit;
      outline: none;
    }}

    textarea {{
      min-height: 180px;
      resize: vertical;
      padding: 14px;
      line-height: 1.55;
    }}

    select {{
      height: 44px;
      padding: 0 12px;
    }}

    textarea:focus,
    select:focus {{
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }}

    .row {{
      display: grid;
      grid-template-columns: 1fr 132px;
      gap: 12px;
      margin-top: 16px;
      align-items: end;
    }}

    button {{
      height: 44px;
      border: 0;
      border-radius: 8px;
      background: var(--accent);
      color: #fff;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
    }}

    button:hover {{
      background: var(--accent-dark);
    }}

    button:disabled {{
      cursor: wait;
      opacity: 0.72;
    }}

    .result {{
      display: none;
      margin-top: 16px;
      border-top: 1px solid var(--border);
      padding-top: 16px;
    }}

    .result.show {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: center;
    }}

    .label {{
      font-size: 26px;
      font-weight: 700;
    }}

    .confidence {{
      color: var(--muted);
      white-space: nowrap;
    }}

    .error {{
      color: #b42318;
      font-size: 14px;
    }}

    @media (max-width: 640px) {{
      main {{
        margin: 28px auto;
      }}

      .row {{
        grid-template-columns: 1fr;
      }}

      .result.show {{
        align-items: flex-start;
        flex-direction: column;
      }}
    }}
  </style>
</head>
<body>
  <main>
    <h1>新闻分类演示</h1>
    <section class="panel">
      <form id="form">
        <label for="text">新闻文本</label>
        <textarea id="text" name="text" placeholder="输入英文新闻文本"></textarea>
        <div class="row">
          <div>
            <label for="model">模型</label>
            <select id="model" name="model">
              {model_options}
            </select>
          </div>
          <button id="submit" type="submit">预测</button>
        </div>
      </form>
      <div id="result" class="result">
        <div>
          <div id="label" class="label"></div>
          <div id="modelName" class="confidence"></div>
        </div>
        <div id="confidence" class="confidence"></div>
      </div>
    </section>
  </main>
  <script>
    const form = document.querySelector("#form");
    const submit = document.querySelector("#submit");
    const result = document.querySelector("#result");
    const label = document.querySelector("#label");
    const confidence = document.querySelector("#confidence");
    const modelName = document.querySelector("#modelName");

    form.addEventListener("submit", async (event) => {{
      event.preventDefault();
      submit.disabled = true;
      submit.textContent = "预测中";
      result.classList.remove("show");
      label.className = "label";

      try {{
        const response = await fetch("/predict", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            text: document.querySelector("#text").value,
            model: document.querySelector("#model").value,
          }}),
        }});
        const data = await response.json();
        if (!response.ok) {{
          throw new Error(data.error || "预测失败");
        }}

        label.textContent = data.label;
        modelName.textContent = data.model;
        confidence.textContent = `置信度 ${{(data.confidence * 100).toFixed(1)}}%`;
      }} catch (error) {{
        label.textContent = error.message;
        label.className = "label error";
        modelName.textContent = "";
        confidence.textContent = "";
      }} finally {{
        result.classList.add("show");
        submit.disabled = false;
        submit.textContent = "预测";
      }}
    }});
  </script>
</body>
</html>
"""
    return html.encode("utf-8")


def create_handler(predictor: Predictor) -> type[BaseHTTPRequestHandler]:
    class DemoHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self._send_bytes(
                    HTTPStatus.OK,
                    render_page(),
                    content_type="text/html; charset=utf-8",
                )
                return
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "device": str(predictor.device),
                        "models": [
                            {"key": option.key, "name": option.name}
                            for option in MODEL_OPTIONS.values()
                        ],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                result = predictor.predict(
                    model_key=str(payload.get("model", "")),
                    text=str(payload.get("text", "")),
                )
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:  # Local demo: show the setup error directly.
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": str(exc)},
                )
                return

            self._send_json(HTTPStatus.OK, result)

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, data, content_type="application/json; charset=utf-8")

        def _send_bytes(
            self,
            status: HTTPStatus,
            data: bytes,
            content_type: str,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DemoHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AG News web demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = Predictor(args.device)

    missing = [
        str(BASE_DIR / option.checkpoint)
        for option in MODEL_OPTIONS.values()
        if not (BASE_DIR / option.checkpoint).exists()
    ]
    if missing:
        raise FileNotFoundError("Missing checkpoint(s): " + ", ".join(missing))

    server = ThreadingHTTPServer((args.host, args.port), create_handler(predictor))
    print(f"Demo running at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
