"""Configuration schemas using dataclasses for type safety."""

from dataclasses import dataclass, field

from config.attack.attack_schema import AttackConfig
from config.model.model_schema import ModelConfig
from config.training.training_schema import TrainingConfig


@dataclass
class Config:
    """Root configuration combining all sub-configs."""

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    experiment_name: str = "nanoimage"
    seed: int = 31416
