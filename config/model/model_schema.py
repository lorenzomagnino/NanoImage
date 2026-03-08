from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    layers: list = field(default_factory=lambda: [784, 64, 64, 10])
    activation: str = "approx_relu"
