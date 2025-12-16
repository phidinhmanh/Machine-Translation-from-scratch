"""
Configuration System for MT System V2

Provides YAML-based configuration loading with dataclass support.
"""

import yaml
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
import os


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    vocab_size: int = 8000
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    ff_expansion: int = 4
    dropout: float = 0.1
    max_len: int = 512


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-4
    warmup_steps: int = 4000
    weight_decay: float = 0.01
    label_smoothing: float = 0.1
    gradient_clip: float = 1.0


@dataclass
class DataConfig:
    """Data and tokenizer configuration."""

    spm_model: str = "models/spm.model"
    max_len: int = 128
    local_data: bool = False
    phomt_dir: str = "data/PhoMT"


@dataclass
class TrainArgConfig:
    """
    Complete training configuration.

    Supports loading from YAML files and command-line argument merging.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    device: str = "cuda"
    save_dir: str = "checkpoints"
    log_interval: int = 100

    @classmethod
    def from_yaml(cls, yaml_path):
        # If a relative path is given, try to find it relative to this file's directory
        if not os.path.isabs(yaml_path):
            # Get the directory where the current script (config.py) is located
            script_dir = os.path.dirname(os.path.abspath(__file__))
            # Go up one level to the project root, then to configs/
            project_root = os.path.dirname(script_dir)
            yaml_path = os.path.join(project_root, yaml_path)

        # Now try to open the file
        with open(yaml_path, "r") as f:
            config_data = yaml.safe_load(f)

        # Use the from_dict method which properly creates nested objects
        return cls.from_dict(config_data)  # This is the key change!

    @classmethod
    def from_dict(cls, config_dict: dict) -> "TrainArgConfig":
        """
        Create configuration from a dictionary.

        Args:
            config_dict: Configuration dictionary

        Returns:
            TrainArgConfig instance
        """
        model_config = ModelConfig(**config_dict.get("model", {}))
        training_config = TrainingConfig(**config_dict.get("training", {}))
        data_config = DataConfig(**config_dict.get("data", {}))

        return cls(
            model=model_config,
            training=training_config,
            data=data_config,
            device=config_dict.get("device", "cuda"),
            save_dir=config_dict.get("save_dir", "checkpoints"),
            log_interval=config_dict.get("log_interval", 100),
        )

    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            "model": {
                "vocab_size": self.model.vocab_size,
                "embed_dim": self.model.embed_dim,
                "num_heads": self.model.num_heads,
                "num_layers": self.model.num_layers,
                "ff_expansion": self.model.ff_expansion,
                "dropout": self.model.dropout,
                "max_len": self.model.max_len,
            },
            "training": {
                "batch_size": self.training.batch_size,
                "epochs": self.training.epochs,
                "learning_rate": self.training.learning_rate,
                "warmup_steps": self.training.warmup_steps,
                "weight_decay": self.training.weight_decay,
                "label_smoothing": self.training.label_smoothing,
                "gradient_clip": self.training.gradient_clip,
            },
            "data": {
                "spm_model": self.data.spm_model,
                "max_len": self.data.max_len,
                "local_data": self.data.local_data,
                "phomt_dir": self.data.phomt_dir,
            },
            "device": self.device,
            "save_dir": self.save_dir,
            "log_interval": self.log_interval,
        }

    def save_yaml(self, yaml_path: str):
        """Save configuration to YAML file."""
        with open(yaml_path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    def __str__(self) -> str:
        """Pretty print configuration."""
        lines = ["TrainArgConfig:"]
        lines.append(
            f"  Model: embed_dim={self.model.embed_dim}, heads={self.model.num_heads}, layers={self.model.num_layers}"
        )
        lines.append(
            f"  Training: lr={self.training.learning_rate}, batch={self.training.batch_size}, epochs={self.training.epochs}"
        )
        lines.append(f"  Data: max_len={self.data.max_len}, spm={self.data.spm_model}")
        lines.append(f"  Device: {self.device}, Save: {self.save_dir}")
        return "\n".join(lines)


def load_config(config_path: Optional[str] = None) -> TrainArgConfig:
    """
    Load configuration from file or use defaults.

    Args:
        config_path: Optional path to YAML config file

    Returns:
        TrainArgConfig instance
    """
    if config_path and Path(config_path).exists():
        return TrainArgConfig.from_yaml(config_path)
    return TrainArgConfig()
