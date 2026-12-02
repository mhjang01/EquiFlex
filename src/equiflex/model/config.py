"""
Configuration management for Flex model.

Provides unified configuration loading from YAML files with dataclass validation.
"""

import yaml
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, Tuple

from .models import FlexConfig
from .loss import LossConfig


@dataclass
class DataConfig:
    """Configuration for data loading."""
    data_dir: str = 'data_v2_plinder/trainval'
    test_data_dir: Optional[str] = 'data_v2_plinder/test'
    pb_data_dir: Optional[str] = 'data/posebusters/featurized'
    batch_size: int = 16
    systems_per_batch: int = 1
    pad_systems: bool = True
    num_workers: int = 16
    shuffle: bool = True
    pin_memory: bool = True
    val_batches: int = 2000
    split_csv: str = 'data_v2_plinder/splits.csv'
    preload: bool = False


@dataclass
class OptimizerConfig:
    """Configuration for optimizer."""
    optimizer_type: str = 'muon'
    muon_lr: float = 5e-3
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.1
    adam_lr: float = 1e-4
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-10
    adam_weight_decay: float = 0.0


@dataclass
class SchedulerConfig:
    """Configuration for learning rate scheduler (linear warmup + linear decay)."""
    warmup_steps: int = 2000
    start_factor: float = 1e-3
    end_factor: float = 1e-5


@dataclass
class EMAConfig:
    """Configuration for Exponential Moving Average."""
    enabled: bool = True
    decay: float = 0.9999


@dataclass
class LoggingConfig:
    """Configuration for logging and checkpointing."""
    use_wandb: bool = False
    wandb_project: str = 'flex'
    wandb_run_name: Optional[str] = 'equiflex_512'
    wandb_entity: Optional[str] = None
    log_every_n_steps: int = 100
    watch_model: bool = True
    watch_log: str = 'all'
    watch_log_freq: int = 10000
    checkpoint_dir: str = 'checkpoints'
    save_top_k: int = 3
    checkpoint_every_n_steps: int = 1000


@dataclass
class TrainingConfig:
    """Configuration for training loop."""
    max_steps: int = 50000
    gradient_clip_val: float = 1.0
    accumulate_grad_batches: int = 16
    val_check_interval: int = 20000
    precision: str = 'bf16-mixed'
    devices: int = 4
    seed: int = 990131
    use_compile: bool = False
    compile_mode: str = 'reduce-overhead'
    phys_loss_warmup_steps: int = 5000
    num_rmsd_samples: int = 30
    num_steps: int = 50
    timestep_sampler: str = 'uniform'
    use_config: bool = True
    reset_optimizer_state: bool = False


@dataclass
class FullConfig:
    """
    Complete configuration for Flex training.

    Combines all sub-configurations into a single object.
    """
    # Sub-configs
    model: FlexConfig = field(default_factory=FlexConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to nested dictionary."""
        return {
            'model': asdict(self.model),
            'loss': asdict(self.loss),
            'data': asdict(self.data),
            'optimizer': asdict(self.optimizer),
            'scheduler': asdict(self.scheduler),
            'ema': asdict(self.ema),
            'logging': asdict(self.logging),
            'training': asdict(self.training),
        }

    def save(self, path: str):
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'FullConfig':
        """Create config from nested dictionary."""
        return cls(
            model=FlexConfig(**config_dict.get('model', {})),
            loss=LossConfig(**config_dict.get('loss', {})),
            data=DataConfig(**config_dict.get('data', {})),
            optimizer=OptimizerConfig(**config_dict.get('optimizer', {})),
            scheduler=SchedulerConfig(**config_dict.get('scheduler', {})),
            ema=EMAConfig(**config_dict.get('ema', {})),
            logging=LoggingConfig(**config_dict.get('logging', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
        )

    @classmethod
    def load(cls, path: str) -> 'FullConfig':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)


def load_config(path: str) -> FullConfig:
    """Load configuration from YAML file."""
    return FullConfig.load(path)


def save_config(config: FullConfig, path: str):
    """Save configuration to YAML file."""
    config.save(path)


def get_default_config() -> FullConfig:
    """Get default configuration."""
    return FullConfig()
