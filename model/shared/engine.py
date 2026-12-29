"""Simple training helper shared by all road/lane model scripts."""

import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess

from .data import IMG_HEIGHT, IMG_WIDTH, load_data
from .metrics import compute_metrics

RUNS_DIR = Path(__file__).resolve().parents[2] / "results" / "runs"
EPOCHS = 100
BATCH_SIZE = 4
LEARNING_RATE = 2e-4
PATIENCE = 8
LANE_FG_WEIGHT = 5.0
LANE_THRESHOLD = 0.8
ROAD_THRESHOLD = 0.45


def set_seed(seed=42):
    """Make random operations reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def make_sample_weights(Y, W, task):
    """Ignore invalid pixels and up-weight lane foreground pixels."""
    if task == "lane":
        return W * np.where(Y == 1, LANE_FG_WEIGHT, 1.0).astype(np.float32)
    return W.astype(np.float32)


def get_epochs(task, model_name, pretrained):
    """Use the same epoch limit for every model."""
    return EPOCHS


def resolve_threshold(task, threshold=None):
    """Use the given threshold, or the task default when none is given."""
    if threshold is not None:
        return threshold
    return LANE_THRESHOLD if task == "lane" else ROAD_THRESHOLD


def probabilities_to_prediction(probabilities, task, threshold=None):
    """Turn model probabilities into foreground masks using a threshold."""
    threshold = resolve_threshold(task, threshold)
    if threshold == 0.5:
        return np.argmax(probabilities, axis=-1)
    return (probabilities[..., 1] >= threshold).astype(np.int32)


def preprocess_images(images, model_name, pretrained):
    """Apply preprocessing only for the pretrained encoders."""
    if not pretrained:
        return images

    pixels = images * 255.0
    if model_name == "fcn":
        return vgg_preprocess(pixels)
    return mobilenet_preprocess(pixels)


def save_json(path, data):
    """Write a small JSON file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


class ValidationMetricsCallback(tf.keras.callbacks.Callback):
    """Compute validation IoU and Dice after every epoch."""

    def __init__(self, x_val, y_val, w_val, task):
        super().__init__()
        self.x_val = x_val
        self.y_val = y_val
        self.w_val = w_val
        self.task = task

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        probabilities = self.model.predict(
            self.x_val, batch_size=BATCH_SIZE, verbose=0
        )
        predictions = probabilities_to_prediction(probabilities, self.task)
        metrics = compute_metrics(self.y_val, predictions, self.w_val)
        logs["val_iou"] = metrics["iou"]
        logs["val_dice"] = metrics["dice"]


def train_model(model, task, model_name, pretrained):
    """Train, evaluate and save one model."""
    set_seed()

    # 1. Load all images and masks for the task.
    X, Y, W, names = load_data(task)

    # 2. Split 80% training / 20% validation.
    split = train_test_split(X, Y, W, names, test_size=0.2, random_state=42)
    X_train, X_val, Y_train, Y_val, W_train, W_val, names_train, names_val = split

    # 3. Preprocess images and build sample weights.
    X_train = preprocess_images(X_train, model_name, pretrained)
    X_val = preprocess_images(X_val, model_name, pretrained)
    weight_train = make_sample_weights(Y_train, W_train, task)
    weight_val = make_sample_weights(Y_val, W_val, task)

    # 4. Choose the output folder.
    mode = "finetune" if pretrained else "full"
    out_dir = RUNS_DIR / f"{task}_{model_name}_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Task: {task} | Model: {model_name} | Pretrained: {pretrained}")
    print(f"Training: {len(X_train)} | Validation: {len(X_val)}")
    print(f"Input size: {IMG_HEIGHT}x{IMG_WIDTH}")

    # 5. Compile the model.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    # 6. Compute validation metrics, save the best model by Dice and stop early.
    callbacks = [
        ValidationMetricsCallback(X_val, Y_val, W_val, task),
        tf.keras.callbacks.ModelCheckpoint(
            str(out_dir / "best_model.keras"),
            monitor="val_dice",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_dice",
            mode="max",
            patience=PATIENCE,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3
        ),
        tf.keras.callbacks.CSVLogger(str(out_dir / "history.csv")),
    ]

    # 7. Train the model.
    history = model.fit(
        X_train,
        Y_train,
        sample_weight=weight_train,
        validation_data=(X_val, Y_val, weight_val),
        epochs=get_epochs(task, model_name, pretrained),
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )

    # 8. Evaluate the best validation-Dice checkpoint.
    model.load_weights(out_dir / "best_model.keras")
    probabilities = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
    predictions = probabilities_to_prediction(probabilities, task)
    metrics = compute_metrics(Y_val, predictions, W_val)

    # 9. Save the model and result files.
    model.save(out_dir / "last_model.keras")
    save_json(
        out_dir / "best_metrics.json",
        {
            "epoch": int(np.argmax(history.history["val_dice"])) + 1,
            "task": task,
            "model": model_name,
            "pretrained": bool(pretrained),
            **metrics,
        },
    )
    save_json(
        out_dir / "split.json",
        {
            "train_images": names_train,
            "val_images": names_val,
            "train_count": len(names_train),
            "val_count": len(names_val),
        },
    )
    save_json(
        out_dir / "run_config.json",
        {
            "model_name": model_name,
            "task": task,
            "pretrained": bool(pretrained),
            "img_size": [IMG_HEIGHT, IMG_WIDTH],
        },
    )

    # 10. Print final scores.
    print(
        f"Pixel Acc: {metrics['pixel_acc'] * 100:.2f}% | "
        f"IoU: {metrics['iou'] * 100:.2f}% | "
        f"mIoU: {metrics['miou'] * 100:.2f}% | "
        f"Dice: {metrics['dice'] * 100:.2f}% | "
        f"Precision: {metrics['precision'] * 100:.2f}% | "
        f"Recall: {metrics['recall'] * 100:.2f}%"
    )
    return metrics
