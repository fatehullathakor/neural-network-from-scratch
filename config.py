"""Central configuration: paths and hyperparameters for every experiment.

Everything that a user might want to tweak lives here so that `train.py`,
`evaluate.py`, `app.py` and the notebook all agree on the same settings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
HISTORY_DIR = OUTPUTS_DIR / "training_history"
ASSETS_DIR = ROOT_DIR / "assets"

for _d in (DATA_DIR, MODELS_DIR, FIGURES_DIR, METRICS_DIR, HISTORY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
INPUT_SIZE = 784          # 28 x 28 pixels, flattened
NUM_CLASSES = 10          # digits 0-9
VALIDATION_SIZE = 6_000   # carved out of the official 60k training images
DEFAULT_SEED = 42


# --------------------------------------------------------------------------- #
# Hyperparameters
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    """Hyperparameters for one training run."""

    name: str
    hidden_sizes: list[int] = field(default_factory=lambda: [128, 64])
    learning_rate: float = 0.1
    epochs: int = 30
    batch_size: int = 64
    seed: int = DEFAULT_SEED
    patience: int = 5              # early stopping patience (epochs)
    min_delta: float = 1e-4        # minimum val-loss improvement that counts
    optimizer: str = "sgd"         # "sgd" (baseline) or "momentum" (optional)
    momentum: float = 0.9          # only used when optimizer == "momentum"

    @property
    def layer_sizes(self) -> list[int]:
        return [INPUT_SIZE, *self.hidden_sizes, NUM_CLASSES]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["layer_sizes"] = self.layer_sizes
        return d


# Baseline: the small 784-10-10 network used in classic "from scratch" tutorials.
BASELINE_CONFIG = TrainConfig(name="baseline", hidden_sizes=[10])

# Improved: two wider hidden layers.
IMPROVED_CONFIG = TrainConfig(name="improved", hidden_sizes=[128, 64])

MODEL_CONFIGS = {"baseline": BASELINE_CONFIG, "improved": IMPROVED_CONFIG}

# Quick mode: a fast smoke test on a data subset (used by tests / CI / demos).
QUICK_TRAIN_SAMPLES = 5_000
QUICK_EPOCHS = 3


def model_path(name: str) -> Path:
    """Location of the best checkpoint for a model name."""
    return MODELS_DIR / f"{name}_model.npz"
