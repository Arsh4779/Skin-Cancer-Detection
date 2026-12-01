"""Train a fast transfer-learning HAM10000 classifier with a cancer-associated head."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "dataset"
DEFAULT_OUTPUT = ROOT / "models"
IMAGE_DIRS = ("HAM10000_images_part_1", "HAM10000_images_part_2")
CLASS_NAMES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
# HAM10000 akiec is actinic keratosis/intraepithelial carcinoma; treat it as
# cancer-associated for the auxiliary screening head, together with bcc and mel.
CANCER_ASSOCIATED_CLASSES = ("akiec", "bcc", "mel")
AUTOTUNE = tf.data.AUTOTUNE


def image_paths(dataset_dir: Path, metadata: pd.DataFrame) -> list[str]:
    lookup: dict[str, str] = {}
    for dirname in IMAGE_DIRS:
        for path in (dataset_dir / dirname).glob("*.jpg"):
            lookup[path.stem] = str(path)
    missing = [image_id for image_id in metadata.image_id if image_id not in lookup]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} image files; run check_dataset.py first")
    return [lookup[image_id] for image_id in metadata.image_id]


def group_split(metadata: pd.DataFrame, test_size: float, seed: int):
    """Choose a lesion-grouped split with class proportions close to the full set."""
    splitter = GroupShuffleSplit(n_splits=30, test_size=test_size, random_state=seed)
    overall = metadata.dx.value_counts(normalize=True).reindex(CLASS_NAMES, fill_value=0).to_numpy()
    best = None
    best_score = float("inf")
    for left, right in splitter.split(metadata, metadata.dx, groups=metadata.lesion_id):
        split = metadata.iloc[right]
        proportions = split.dx.value_counts(normalize=True).reindex(CLASS_NAMES, fill_value=0).to_numpy()
        size_error = abs(len(right) / len(metadata) - test_size)
        score = float(np.mean(np.abs(proportions - overall)) + size_error)
        if score < best_score:
            best, best_score = (left, right), score
    return best


def make_dataset(paths, labels, risk_labels, size: int, batch_size: int,
                 training: bool, seed: int, diagnosis_weights=None, risk_weights=None):
    n = len(paths)
    diagnosis_weights = np.ones(n, dtype=np.float32) if diagnosis_weights is None else diagnosis_weights
    risk_weights = np.ones(n, dtype=np.float32) if risk_weights is None else risk_weights
    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels, risk_labels, diagnosis_weights, risk_weights)
    )
    if training:
        ds = ds.shuffle(min(n, 4096), seed=seed, reshuffle_each_iteration=True)

    def load(path, diagnosis, cancer, diagnosis_weight, cancer_weight):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (size, size), antialias=True)
        image = tf.cast(image, tf.float32)  # Keep 0..255; scaling is inside the model.
        if training:
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_flip_up_down(image)
            image = tf.image.random_brightness(image, max_delta=12.0)
            image = tf.clip_by_value(image, 0.0, 255.0)
        targets = {"diagnosis": diagnosis, "cancer_risk": tf.cast(cancer, tf.float32)}
        weights = {"diagnosis": diagnosis_weight, "cancer_risk": cancer_weight}
        return image, targets, weights

    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)


def build_model(size: int, classes: int, weights: str, alpha: float):
    inputs = tf.keras.Input(shape=(size, size, 3), name="image")
    x = tf.keras.layers.RandomFlip("horizontal_and_vertical", name="augmentation_flip")(inputs)
    x = tf.keras.layers.RandomRotation(0.06, name="augmentation_rotation")(x)
    x = tf.keras.layers.RandomContrast(0.1, name="augmentation_contrast")(x)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1, name="mobilenet_scaling")(x)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(size, size, 3), include_top=False, weights=weights, alpha=alpha,
    )
    backbone.trainable = False
    features = backbone(x, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.3)(features)
    shared = tf.keras.layers.Dense(192, activation="relu")(features)
    shared = tf.keras.layers.Dropout(0.2)(shared)
    diagnosis = tf.keras.layers.Dense(classes, activation="softmax", name="diagnosis")(shared)
    cancer_risk = tf.keras.layers.Dense(1, activation="sigmoid", name="cancer_risk")(shared)
    model = tf.keras.Model(inputs, {"diagnosis": diagnosis, "cancer_risk": cancer_risk}, name="ham10000_mobilenetv2")
    return model, backbone


def compile_model(model, learning_rate: float):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "diagnosis": tf.keras.losses.SparseCategoricalCrossentropy(),
            "cancer_risk": tf.keras.losses.BinaryCrossentropy(),
        },
        loss_weights={"diagnosis": 1.0, "cancer_risk": 1.0},
        metrics={
            "diagnosis": [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
            "cancer_risk": [tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.AUC(name="auc")],
        },
    )


def checkpoint_callbacks(model_path: Path, patience: int, initial_best=None, append_history=False,
                         monitor: str = "val_loss", early_stopping: bool = True):
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor=monitor, save_best_only=True, mode="min",
            initial_value_threshold=initial_best,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.3,
                                             patience=max(1, patience // 2), min_lr=1e-7),
        tf.keras.callbacks.CSVLogger(model_path.parent / "training_history.csv", append=append_history),
    ]
    if early_stopping:
        callbacks.insert(1, tf.keras.callbacks.EarlyStopping(
            monitor=monitor, patience=patience, restore_best_weights=True, mode="min",
        ))
    return callbacks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--head-epochs", type=int, default=8, help="Epochs with the pretrained backbone frozen")
    parser.add_argument("--fine-tune-epochs", type=int, default=4, help="Additional low-learning-rate epochs")
    parser.add_argument("--fine-tune-layers", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--alpha", type=float, default=0.75, help="MobileNetV2 width multiplier; smaller is faster")
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet",
                        help="Use ImageNet transfer learning (download/cached) or train from scratch")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-data", action="store_true",
                        help="Train on every image; no held-out validation/test metrics are produced")
    args = parser.parse_args()
    if args.head_epochs < 1 or args.fine_tune_epochs < 0 or args.batch_size < 1 or args.image_size < 96:
        parser.error("head epochs and batch size must be positive; fine-tune epochs nonnegative; image size at least 96")
    if args.fine_tune_layers < 0 or not 0 < args.alpha <= 1:
        parser.error("fine-tune layers must be nonnegative and alpha must be in (0, 1]")
    if not 0 < args.validation_fraction < 1 or not 0 < args.test_fraction < 1 or args.validation_fraction + args.test_fraction >= 1:
        parser.error("validation and test fractions must be positive and sum to less than 1")

    tf.keras.utils.set_random_seed(args.seed)
    metadata = pd.read_csv(args.dataset / "HAM10000_metadata.csv")
    required = {"image_id", "lesion_id", "dx"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Metadata must include {sorted(required)}")
    unknown = sorted(set(metadata.dx) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Unexpected diagnosis labels: {unknown}")
    paths = np.asarray(image_paths(args.dataset, metadata))
    labels = np.asarray([CLASS_NAMES.index(label) for label in metadata.dx], dtype=np.int32)
    risk_labels = np.asarray([int(label in CANCER_ASSOCIATED_CLASSES) for label in metadata.dx], dtype=np.int32)

    if args.all_data:
        train_idx = np.arange(len(metadata))
        val_idx = test_idx = np.asarray([], dtype=np.int64)
    else:
        train_val_idx, test_idx = group_split(metadata, args.test_fraction, args.seed)
        train_relative, val_relative = group_split(
            metadata.iloc[train_val_idx].reset_index(drop=True),
            args.validation_fraction / (1.0 - args.test_fraction), args.seed + 1,
        )
        train_idx, val_idx = train_val_idx[train_relative], train_val_idx[val_relative]

    present = np.unique(labels[train_idx])
    diagnosis_class_weights = compute_class_weight("balanced", classes=present, y=labels[train_idx])
    diagnosis_weight_map = dict(zip(present, diagnosis_class_weights))
    diagnosis_sample_weights = np.asarray([diagnosis_weight_map[y] for y in labels[train_idx]], dtype=np.float32)
    binary_classes = np.unique(risk_labels[train_idx])
    risk_class_weights = compute_class_weight("balanced", classes=binary_classes, y=risk_labels[train_idx])
    risk_weight_map = dict(zip(binary_classes, risk_class_weights))
    risk_sample_weights = np.asarray([risk_weight_map[y] for y in risk_labels[train_idx]], dtype=np.float32)

    train_ds = make_dataset(paths[train_idx], labels[train_idx], risk_labels[train_idx],
                            args.image_size, args.batch_size, True, args.seed,
                            diagnosis_sample_weights, risk_sample_weights)
    train_eval_ds = make_dataset(paths[train_idx], labels[train_idx], risk_labels[train_idx],
                                 args.image_size, args.batch_size, False, args.seed)
    val_ds = None if args.all_data else make_dataset(
        paths[val_idx], labels[val_idx], risk_labels[val_idx],
        args.image_size, args.batch_size, False, args.seed,
    )
    test_ds = None if args.all_data else make_dataset(
        paths[test_idx], labels[test_idx], risk_labels[test_idx],
        args.image_size, args.batch_size, False, args.seed,
    )

    model, backbone = build_model(args.image_size, len(CLASS_NAMES),
                                  None if args.weights == "none" else args.weights, args.alpha)
    compile_model(model, learning_rate=1e-3)
    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "skin_cancer_model.keras"
    if args.all_data:
        print(f"Training classifier head on all {len(train_idx):,} dataset images; no held-out evaluation will be produced.")
    else:
        print(f"Training classifier head on {len(train_idx):,} images; validating on {len(val_idx):,}.")
    head_history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.head_epochs,
        callbacks=checkpoint_callbacks(
            model_path, args.patience, monitor="loss" if args.all_data else "val_loss",
            early_stopping=not args.all_data,
        ), verbose=1,
    )
    best_loss = min(head_history.history["loss"])
    monitor = "loss" if args.all_data else "val_loss"

    if args.fine_tune_epochs > 0 and args.fine_tune_layers > 0:
        backbone.trainable = True
        cutoff = max(0, len(backbone.layers) - args.fine_tune_layers)
        for layer in backbone.layers[:cutoff]:
            layer.trainable = False
        for layer in backbone.layers[cutoff:]:
            # Keep BatchNorm in inference mode for small dermatoscopic batches.
            layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
        compile_model(model, learning_rate=1e-5)
        print(f"Fine-tuning the last {args.fine_tune_layers} backbone layers at a lower learning rate.")
        fine_history = model.fit(
            train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs,
            callbacks=checkpoint_callbacks(
                model_path, args.patience, initial_best=best_loss,
                append_history=True, monitor=monitor, early_stopping=not args.all_data,
            ),
            verbose=1,
        )
        best_loss = min(best_loss, *fine_history.history["loss"])

    best_model = tf.keras.models.load_model(model_path)
    if args.all_data:
        metrics = {
            "evaluation": "in-sample training metrics only; no held-out validation or test set",
            "training": {key: float(value) for key, value in best_model.evaluate(train_eval_ds, return_dict=True, verbose=0).items()},
            "class_names": list(CLASS_NAMES),
            "split_sizes": {"train": int(len(train_idx)), "validation": 0, "test": 0},
        }
        with (args.output / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
        config = {
            "class_names": list(CLASS_NAMES),
            "image_size": args.image_size,
            "input_scale": "0_to_255",
            "architecture": "MobileNetV2",
            "cancer_associated_classes": list(CANCER_ASSOCIATED_CLASSES),
            "cancer_threshold": 0.5,
            "trained_on_all_data": True,
        }
        with (args.output / "model_config.json").open("w", encoding="utf-8") as file:
            json.dump(config, file, indent=2)
        print(json.dumps(metrics, indent=2))
        print(f"Saved all-data model and training report to {args.output.resolve()}")
        return 0

    outputs = best_model.predict(test_ds, verbose=1)
    diagnosis_scores = outputs["diagnosis"]
    risk_scores = outputs["cancer_risk"].reshape(-1)
    diagnosis_predictions = diagnosis_scores.argmax(axis=1)
    risk_predictions = (risk_scores >= 0.5).astype(np.int32)
    true_diagnosis = labels[test_idx]
    true_risk = risk_labels[test_idx]
    report = classification_report(
        true_diagnosis, diagnosis_predictions, labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0,
    )
    binary_matrix = confusion_matrix(true_risk, risk_predictions, labels=[0, 1])
    tn, fp, fn, tp = binary_matrix.ravel()
    try:
        risk_auc = float(roc_auc_score(true_risk, risk_scores))
    except ValueError:
        risk_auc = None
    try:
        test_metrics = best_model.evaluate(test_ds, return_dict=True, verbose=0)
    except TypeError:
        test_metrics = {}
    metrics = {
        "test": {key: float(value) for key, value in test_metrics.items()},
        "diagnosis_report": report,
        "diagnosis_confusion_matrix": confusion_matrix(true_diagnosis, diagnosis_predictions, labels=range(len(CLASS_NAMES))).tolist(),
        "cancer_associated": {
            "classes": list(CANCER_ASSOCIATED_CLASSES),
            "threshold": 0.5,
            "auc": risk_auc,
            "confusion_matrix_labels": ["benign", "cancer_associated"],
            "confusion_matrix": binary_matrix.tolist(),
            "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        },
        "class_names": list(CLASS_NAMES),
        "split_sizes": {"train": int(len(train_idx)), "validation": int(len(val_idx)), "test": int(len(test_idx))},
    }
    with (args.output / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    config = {
        "class_names": list(CLASS_NAMES),
        "image_size": args.image_size,
        "input_scale": "0_to_255",
        "architecture": "MobileNetV2",
        "cancer_associated_classes": list(CANCER_ASSOCIATED_CLASSES),
        "cancer_threshold": 0.5,
    }
    with (args.output / "model_config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    print(json.dumps({"test": metrics["test"], "cancer_associated": metrics["cancer_associated"]}, indent=2))
    print(f"Saved model and reports to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
