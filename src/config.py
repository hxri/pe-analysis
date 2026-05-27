from dataclasses import dataclass
from typing import Literal


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    max_seq_len: int = 512
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    d_ff: int = 1536
    dropout: float = 0.1
    pe_type: Literal["sinusoidal", "learned", "rope", "none"] = "sinusoidal"


@dataclass
class TrainConfig:
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    epochs: int = 20
    warmup_steps: int = 500
    max_seq_len: int = 512
    eval_interval: int = 250
    seed: int = 42
    device: str = "mps"
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"


PE_TYPES = ["sinusoidal", "learned", "rope", "none"]
