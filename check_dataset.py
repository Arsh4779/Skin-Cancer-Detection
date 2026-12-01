"""Validate the local HAM10000 metadata and image files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "dataset"
IMAGE_DIRS = ("HAM10000_images_part_1", "HAM10000_images_part_2")
REQUIRED_COLUMNS = {"lesion_id", "image_id", "dx"}


def validate_dataset(dataset_dir: Path, inspect_images: bool = False) -> int:
    metadata_path = dataset_dir / "HAM10000_metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    metadata = pd.read_csv(metadata_path)
    missing_columns = REQUIRED_COLUMNS - set(metadata.columns)
    if missing_columns:
        raise ValueError(f"Metadata is missing columns: {', '.join(sorted(missing_columns))}")
    if metadata.empty:
        raise ValueError("Metadata contains no records")
    if metadata[["image_id", "lesion_id", "dx"]].isna().any().any():
        raise ValueError("image_id, lesion_id, and dx must not contain empty values")
    if metadata["image_id"].duplicated().any():
        duplicates = metadata.loc[metadata.image_id.duplicated(), "image_id"].head(5).tolist()
        raise ValueError(f"Duplicate image_id values found: {duplicates}")

    image_index: dict[str, Path] = {}
    for dirname in IMAGE_DIRS:
        folder = dataset_dir / dirname
        if folder.is_dir():
            image_index.update({p.stem: p for p in folder.glob("*.jpg")})
    expected = set(metadata["image_id"].astype(str))
    missing = sorted(expected - image_index.keys())
    unused = sorted(image_index.keys() - expected)
    if missing:
        raise FileNotFoundError(f"{len(missing)} metadata images are missing (examples: {missing[:5]})")
    if inspect_images:
        bad = []
        for image_id in expected:
            try:
                with Image.open(image_index[image_id]) as image:
                    image.verify()
            except (OSError, UnidentifiedImageError):
                bad.append(image_id)
        if bad:
            raise ValueError(f"{len(bad)} unreadable images found (examples: {bad[:5]})")

    print(f"Dataset: {dataset_dir}")
    print(f"Metadata rows: {len(metadata):,}")
    print(f"Matched images: {len(expected):,}")
    print(f"Images not referenced by metadata: {len(unused):,}")
    print("Class counts:")
    print(metadata["dx"].value_counts().sort_index().to_string())
    if "age" in metadata.columns:
        print(f"Missing ages: {metadata.age.isna().sum():,}")
    if "sex" in metadata.columns:
        print(f"Missing sex values: {metadata.sex.isna().sum():,}")
    if inspect_images:
        print("Image integrity: passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="HAM10000 dataset directory")
    parser.add_argument("--verify-images", action="store_true", help="Decode every image to check for corruption")
    args = parser.parse_args()
    return validate_dataset(args.dataset, args.verify_images)


if __name__ == "__main__":
    raise SystemExit(main())
