# Fashion Image Retrieval and Model Compression

End-to-end deep learning project for FashionMNIST item classification, visual similarity search, and compact deployment-oriented model compression.

The pipeline compares CNN backbones, fine-tunes the selected backbone as a metric-learning retrieval model, then evaluates pruning and knowledge distillation as compression strategies.

## Highlights

- Standard CNN vs depthwise-separable CNN classification baseline.
- Batch-hard triplet learning for image retrieval embeddings.
- Recall@1 / Recall@5 retrieval evaluation.
- t-SNE and nearest-neighbour visualizations for qualitative inspection.
- Global L1 unstructured pruning and compact-student knowledge distillation.

## Project Structure

```text
.
├── scripts/
│   ├── train_classifier.py
│   ├── train_retrieval.py
│   ├── compress_pruning.py
│   ├── compress_distillation.py
│   ├── visualize_retrieval.py
│   └── visualize_embeddings.py
├── src/
│   ├── config.py
│   ├── data.py
│   ├── losses.py
│   └── models.py
├── report/
│   ├── report.tex
│   ├── embedding_tsne.png
│   └── retrieval_examples.png
├── requirements.txt
└── README.md
```

Generated datasets, checkpoints, Python caches, and old submission bundles are excluded from git.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is optional, but useful for retrieval training and compression experiments.

## Reproduce The Pipeline

Train the classification backbones:

```bash
python scripts/train_classifier.py
```

Train the retrieval model from the selected classifier checkpoint:

```bash
python scripts/train_retrieval.py --backbone separable_cnn
```

Create qualitative retrieval outputs:

```bash
python scripts/visualize_retrieval.py --backbone separable_cnn
python scripts/visualize_embeddings.py --backbone separable_cnn
```

Run compression experiments:

```bash
python scripts/compress_pruning.py --backbone separable_cnn
python scripts/compress_distillation.py --backbone separable_cnn
```

## Outputs

| Path | Description |
|---|---|
| `checkpoints/part_a_cnn.pt` | Standard CNN classifier checkpoint |
| `checkpoints/part_a_separable_cnn.pt` | Separable CNN classifier checkpoint |
| `checkpoints/part_b_retrieval.pt` | Metric-learning retrieval model |
| `checkpoints/part_c_pruned.pt` | Pruned retrieval model |
| `checkpoints/part_c_student.pt` | Distilled compact retrieval model |
| `report/retrieval_examples.png` | Query and top-5 nearest-neighbour grid |
| `report/embedding_tsne.png` | t-SNE projection of retrieval embeddings |

Checkpoints are intentionally gitignored because they are generated artifacts.

## Notes

- Seeds are fixed with `SEED=42` for reproducibility.
- The dataset downloads automatically through `torchvision.datasets.FashionMNIST`.
- Tested with Python 3.11, PyTorch 2.x, and scikit-learn 1.5.
- FLOPs for unstructured pruning are estimated from surviving weights; real speedups require sparse-kernel support.
