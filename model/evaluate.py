"""Evaluate a trained checkpoint.

Example (run from the repository root):

    python model/evaluate.py --checkpoint results/runs/road_fcn_full/best_model.keras
"""

import argparse
import json
import sys
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from shared.checkpoint import load_checkpoint  # noqa: E402
from shared.data import load_data  # noqa: E402
from shared.engine import preprocess_images, probabilities_to_prediction  # noqa: E402
from shared.metrics import compute_metrics  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "train", "all"), default="val")
    args = parser.parse_args()

    model, config = load_checkpoint(args.checkpoint)
    X, Y, W, names = load_data(config["task"])

    if args.split != "all":
        split_path = args.checkpoint.parent / "split.json"
        with open(split_path) as f:
            split = json.load(f)
        wanted = set(split[f"{args.split}_images"])
        keep = [i for i, name in enumerate(names) if name in wanted]
        X, Y, W = X[keep], Y[keep], W[keep]

    X = preprocess_images(X, config["model_name"], config["pretrained"])
    probabilities = model.predict(X, batch_size=2, verbose=0)
    predictions = probabilities_to_prediction(probabilities, config["task"])
    metrics = compute_metrics(Y, predictions, W)

    result = {
        "checkpoint": str(args.checkpoint),
        "task": config["task"],
        "model": config["model_name"],
        "pretrained": config["pretrained"],
        "split": args.split,
        "num_images": len(X),
        "metrics": metrics,
    }

    out_path = args.checkpoint.parent / f"eval_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
