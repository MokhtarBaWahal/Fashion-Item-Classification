# Source Modules

Reusable code for the Fashion image retrieval pipeline.

- `config.py`: shared experiment constants, dataset sizes, and random seed.
- `data.py`: deterministic FashionMNIST splits and dataloaders.
- `models.py`: standard CNN, separable CNN, and compact separable CNN architectures.
- `losses.py`: metric-learning and relational distillation losses.

Runnable experiment entry points live in `../scripts`.
