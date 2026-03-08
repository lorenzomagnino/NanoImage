from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """Training hyperparameters configuration."""

    learning_rate: float = 1.6666666666666667e-4
    epochs: int = 1
    sampling: str = "linear"
