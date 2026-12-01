"""Predict HAM10000 diagnosis probabilities for one or more lesion images."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "models"


def predict(image_paths: list[Path], model_dir: Path, top_k: int = 3) -> list[dict]:
    model_path = model_dir / "skin_cancer_model.keras"
    config_path = model_dir / "model_config.json"
    if not model_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Model files not found in {model_dir}. Train a model with train.py first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    class_names = config["class_names"]
    size = int(config["image_size"])
    model = tf.keras.models.load_model(model_path)
    batch = []
    for path in image_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        raw = tf.io.read_file(str(path))
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.resize(image, (size, size), antialias=True)
        image = tf.cast(image, tf.float32)
        if config.get("input_scale", "0_to_1") == "0_to_1":
            image = image / 255.0
        batch.append(image)
    output = model.predict(tf.stack(batch), verbose=0)
    if isinstance(output, dict):
        probabilities = output["diagnosis"]
        cancer_scores = output.get("cancer_risk")
    else:  # Backward compatibility with the original seven-class checkpoint.
        probabilities = output
        cancer_scores = None
    results = []
    for index, (path, scores) in enumerate(zip(image_paths, probabilities)):
        order = np.argsort(scores)[::-1][:max(1, min(top_k, len(class_names)))]
        result = {
            "image": str(path.resolve()),
            "prediction": class_names[int(order[0])],
            "confidence": float(scores[order[0]]),
            "probabilities": {class_names[int(i)]: float(scores[i]) for i in order},
        }
        if cancer_scores is not None:
            cancer_probability = float(np.asarray(cancer_scores).reshape(-1)[index])
            threshold = float(config.get("cancer_threshold", 0.5))
            result["cancer_assessment"] = {
                "label": "Cancer-associated category favored" if cancer_probability >= threshold else "Benign category favored",
                "cancer_associated_probability": cancer_probability,
                "benign_category_probability": 1.0 - cancer_probability,
                "threshold": threshold,
                "warning": "This model result cannot rule cancer in or out; seek clinical assessment for concerns.",
            }
        else:
            result["cancer_assessment"] = {
                "label": "Unavailable: this checkpoint has no cancer-risk head",
                "warning": "Retrain with train.py to enable the benign-versus-cancer-associated output.",
            }
        results.append(result)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="Image file(s) to classify")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--top-k", type=int, default=3, help="Number of highest class probabilities to print")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    for result in predict(args.images, args.model_dir, args.top_k):
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
