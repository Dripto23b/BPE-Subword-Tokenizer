"""Define the dataset and model directories for the BPE tokenizer."""

from pathlib import Path

# Anchor paths to this file so scripts work from any working directory.

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATASETS_DIR = BASE_DIR / "datasets"


def get_tokenizer_path(vocab_size):
    """Return the model path for the requested target vocabulary size."""

    filename = f"tokenizer_{vocab_size}.json"
    return MODELS_DIR / filename
