from dataclasses import dataclass
from pathlib import Path
import os

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL = os.environ.get("MODEL", "mimir")

LLM = {
    "mimir": ("danish-foundation-models/DFM-Mimir-v1.5", 0.010334),
    "qwen": ("Qwen/Qwen3-4B",                            0.021953), # Qwen3-4B, RMS of input embeddings
    "hrm": ("sapientinc/HRM-Text-1B",                    0.026557)
    }

@dataclass(frozen=True)
class ProjectorTrainConfig:
    """Stage-1 config: train the projector only, with vision encoder and Mimir ."""

    vision_model_name: str = "google/siglip2-base-patch16-256"
    llm_model_name: str = LLM[MODEL][0]
    target_rms: float = LLM[MODEL][1] # by language_model/analysis/rms.py

    dataset_name: str = "allenai/pixmo-cap"
    dataset_split: str = "train"
    max_samples: int | None = 20_000

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    instruction: str = "Describe the image."

    mlp_in_dim: int = 768
    mlp_hidden_dim: int = 2048
    mlp_out_dim: int = 1536            # Mimir hidden size
    #mlp_out_dim: int = 2560           # Qwen3-4B hidden size
  
    

    batch_size: int = 1
    learning_rate: float = 1e-3
    num_epochs: int = int(os.environ.get("EPOCHS", "5"))

    image_cache_dir: Path = PROJECT_ROOT / "data" / "image_cache"
    log_dir: Path = PROJECT_ROOT / "pipeline" / "training" / "model_saves" / os.environ.get("RUN_GROUP", "") / "logs"
    checkpoint_dir: Path = PROJECT_ROOT / "pipeline" / "training" / "model_saves" / os.environ.get("RUN_GROUP", "")

    # train/eval/test dir
    TRAIN_COUNT = os.environ.get("TRAIN_COUNT", 
        #"1k"
        "1k-git"
        #"10k"
        #"28k"
        #"76k"
    )
    data_root: Path = PROJECT_ROOT / os.environ.get("DATA_DIR", "")

    train_dir: Path = data_root / f"data-{TRAIN_COUNT}" / "train"
    eval_dir:  Path = data_root / f"data-{TRAIN_COUNT}" / "eval"
    test_dir:  Path = data_root / f"data-{TRAIN_COUNT}" / "test"
