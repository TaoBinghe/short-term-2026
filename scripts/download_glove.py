"""Download and extract a selected GloVe 6B embedding file."""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path


GLOVE_URL = "https://nlp.stanford.edu/data/glove.6B.zip"
SUPPORTED_DIMS = {50, 100, 200, 300}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download GloVe 6B embeddings.")
    parser.add_argument(
        "--dim",
        type=int,
        default=300,
        choices=sorted(SUPPORTED_DIMS),
        help="Embedding dimension to extract.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/glove",
        help="Directory for the downloaded and extracted GloVe file.",
    )
    parser.add_argument(
        "--url",
        default=GLOVE_URL,
        help="Download URL for glove.6B.zip.",
    )
    return parser.parse_args()


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    print(f"Saving to {destination}")

    with urllib.request.urlopen(url) as response:
        total = int(response.headers.get("Content-Length", "0"))
        downloaded = 0
        chunk_size = 1024 * 1024
        with destination.open("wb") as file:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                file.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = downloaded / total * 100
                    print(
                        f"\rDownloaded {downloaded / 1024 / 1024:.1f} MB "
                        f"({percent:.1f}%)",
                        end="",
                    )
        print()


def extract_glove(zip_path: Path, output_dir: Path, dim: int) -> Path:
    target_name = f"glove.6B.{dim}d.txt"
    target_path = output_dir / target_name
    if target_path.exists():
        print(f"Found existing {target_path}")
        return target_path

    print(f"Extracting {target_name}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extract(target_name, path=output_dir)
    return target_path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_path = output_dir / "glove.6B.zip"
    target_path = output_dir / f"glove.6B.{args.dim}d.txt"

    if not target_path.exists() and not zip_path.exists():
        download_file(args.url, zip_path)
    elif zip_path.exists():
        print(f"Using existing archive {zip_path}")

    if not zip_path.exists() and not target_path.exists():
        print("GloVe archive was not downloaded.", file=sys.stderr)
        raise SystemExit(1)

    if target_path.exists():
        print(f"GloVe file is ready: {target_path}")
        return

    extracted_path = extract_glove(zip_path, output_dir, args.dim)
    print(f"GloVe file is ready: {extracted_path}")


if __name__ == "__main__":
    main()
