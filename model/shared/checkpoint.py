"""Save and load Keras checkpoints with their run configuration."""

import json
from pathlib import Path

from tensorflow import keras


def load_checkpoint(checkpoint_path):
    """Load a saved model and its run configuration."""
    checkpoint_path = Path(checkpoint_path)
    with open(checkpoint_path.parent / "run_config.json") as f:
        config = json.load(f)
    model = keras.models.load_model(checkpoint_path, compile=False)
    return model, config
