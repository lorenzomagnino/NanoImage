from dataclasses import dataclass


@dataclass
class AttackConfig:
    """FGSM attack configuration."""

    epsilon: float = 0.009
    search_method: str = "linear"
    epsilon_max: float = 0.3
    epsilon_step: float = 0.001
