# AG News CNN-BiLSTM

This project implements CNN-BiLSTM baselines for AG News text classification.
It includes the original CNN-BiLSTM model, a CNN-BiLSTM with attention pooling,
and GloVe-initialized attention variants.

AG News is a 4-class news topic classification dataset:

- World
- Sports
- Business
- Sci/Tech

## Project Structure

```text
.
|-- README.md
|-- requirements.txt
|-- main.py
|-- train.py
|-- configs/
|   |-- default.yaml
|   |-- baseline.yaml
|   |-- glove_attention.yaml
|   `-- glove_attention_max.yaml
|-- modules/
|   |-- __init__.py
|   |-- dataset.py
|   |-- embeddings.py
|   |-- model.py
|   `-- tokenizer.py
|-- scripts/
|   |-- __init__.py
|   |-- compare_results.py
|   `-- download_glove.py
|-- utils/
|   |-- __init__.py
|   |-- config.py
|   |-- logger.py
|   |-- metrics.py
|   `-- seed.py
|-- data/
|   `-- glove/
|       `-- .gitkeep
|-- checkpoints/
|   `-- .gitkeep
`-- outputs/
    `-- .gitkeep
```

## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

The AG News dataset is loaded with HuggingFace `datasets`, so the first run
needs network access to download the dataset.

## Models

### CNN-BiLSTM Baseline

The baseline model uses random word embeddings, multi-kernel 1D CNN,
bidirectional LSTM, max pooling, dropout, and a linear classification head.

### CNN-BiLSTM-Attention

The attention model replaces max pooling with additive attention pooling after
the BiLSTM output. Padding positions are masked before softmax.

### CNN-BiLSTM-Attention + GloVe

The GloVe attention model initializes the embedding layer with
`glove.6B.300d.txt`, keeps embeddings trainable by default, and uses early
stopping on validation macro-F1.

### CNN-BiLSTM-Attention+Max + GloVe

This variant concatenates additive attention pooling and masked max pooling
after the BiLSTM output. The classifier receives both global attended context
and strong keyword-style max features.

## Download GloVe

Download and extract the 300-dimensional GloVe 6B file:

```bash
python scripts/download_glove.py --dim 300 --output-dir data/glove
```

Expected file:

```text
data/glove/glove.6B.300d.txt
```

If automatic download is blocked, place `glove.6B.300d.txt` in that directory
manually.

## Train

Train the baseline model:

```bash
python main.py --mode train --config configs/baseline.yaml
```

Train the GloVe attention model:

```bash
python main.py --mode train --config configs/glove_attention.yaml
```

Train the GloVe attention+max model:

```bash
python main.py --mode train --config configs/glove_attention_max.yaml
```

The two experiments save to separate directories:

```text
checkpoints/baseline/best.pt
checkpoints/glove_attention/best.pt
checkpoints/glove_attention_max/best.pt
outputs/baseline/run.log
outputs/glove_attention/run.log
outputs/glove_attention_max/run.log
```

## Compare Results

After both training runs finish:

```bash
python scripts/compare_results.py --baseline outputs/baseline/run.log --candidate outputs/glove_attention/run.log
```

The script reports best validation macro-F1, test accuracy, test macro-F1, and
the test-set delta between the candidate and baseline.

## Test A Checkpoint

Evaluate a trained baseline checkpoint:

```bash
python main.py --mode test --config configs/baseline.yaml --checkpoint checkpoints/baseline/best.pt
```

Evaluate a trained GloVe attention checkpoint:

```bash
python main.py --mode test --config configs/glove_attention.yaml --checkpoint checkpoints/glove_attention/best.pt
```

Evaluate a trained GloVe attention+max checkpoint:

```bash
python main.py --mode test --config configs/glove_attention_max.yaml --checkpoint checkpoints/glove_attention_max/best.pt
```
