"""Lazy TensorFlow model loading and image inference."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


@lru_cache(maxsize=1)
def load_classifier(model_dir: str):
    import tensorflow as tf

    directory = Path(model_dir)
    config_path = directory / "model_config.json"
    model_path = directory / "skin_cancer_model.keras"
    if not config_path.is_file() or not model_path.is_file():
        raise FileNotFoundError("Model files are missing. Train the classifier with train.py first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return tf.keras.models.load_model(model_path), config


def classify(upload, model_dir: str):
    model, config = load_classifier(model_dir)
    try:
        with Image.open(upload) as source:
            image = source.convert("RGB")
            size = int(config["image_size"])
            image = image.resize((size, size), Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("That file could not be read as an image. Try a JPEG, PNG, or WebP image.") from exc
    array = np.asarray(image, dtype=np.float32)
    if config.get("input_scale", "0_to_1") == "0_to_1":
        array /= 255.0
    output = model.predict(np.expand_dims(array, axis=0), verbose=0)
    if isinstance(output, dict):
        scores = output["diagnosis"][0]
        cancer_probability = float(np.asarray(output["cancer_risk"]).reshape(-1)[0])
    else:  # Original checkpoint had a single seven-class output.
        scores = output[0]
        cancer_probability = None
    names = config["class_names"]
    order = np.argsort(scores)[::-1][: min(5, len(names))]
    result = {
        "prediction": names[int(order[0])],
        "confidence": float(scores[order[0]]),
        "probabilities": [{"label": names[int(i)], "score": float(scores[i])} for i in order],
    }
    if cancer_probability is not None:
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
    return result
