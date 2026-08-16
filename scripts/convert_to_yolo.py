"""Convert LOCO's COCO-format labels (subsets 2, 3, 5 only) into YOLO format.

Reuses ``LocoDataset`` for the image list and train/validation split so the YOLO
data is identical to what the torchvision baseline trains and validates on: only
subsets 2, 3, and 5, with the same deterministic every-5th-image holdout. Subsets
1 and 4 are never touched here.

Images are symlinked (not copied) into ``images/<split>/<image_id>.<ext>`` next to
their label at ``labels/<split>/<image_id>.txt``, the layout Ultralytics expects.
Box coordinates are converted from COCO's absolute ``[x, y, width, height]`` to
YOLO's normalized ``[x_center, y_center, width, height]`` (each divided by the
image's own width or height, so all four numbers land in [0, 1]).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset import LocoDataset
from utils.config import load_config


def _is_valid_annotation(annotation: dict) -> bool:
    """Match the exact filter ``LocoDataset.__getitem__`` applies at train time."""
    _, _, width, height = annotation["bbox"]
    return not annotation.get("iscrowd", 0) and width > 0 and height > 0


def _image_suffix(image_path: Path) -> str:
    suffix = image_path.suffix
    return suffix if suffix else ".jpg"


def convert_split(dataset: LocoDataset, output_dir: Path, split_name: str) -> int:
    """Write symlinked images and YOLO label files for one split. Returns image count."""
    images_dir = output_dir / "images" / split_name
    labels_dir = output_dir / "labels" / split_name
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for image in dataset.images:
        image_id = image["id"]
        width, height = image["width"], image["height"]
        source_path = dataset.image_paths[image_id]

        link_path = images_dir / f"{image_id}{_image_suffix(source_path)}"
        if not link_path.exists():
            link_path.symlink_to(source_path.resolve())

        lines = []
        for annotation in dataset.annotations.get(image_id, []):
            if not _is_valid_annotation(annotation):
                continue
            x, y, w, h = annotation["bbox"]

            # --- Class numbering shift: LocoDataset -> YOLO ---
            # LocoDataset numbers classes 1..N with 0 reserved for "background"
            # (torchvision's convention). YOLO has no background class and expects
            # 0-indexed ids, so we subtract 1. This is the exact inverse of what the
            # evaluation wrapper (Phase 2) must do when reading YOLO's predictions
            # back, and it is also written to class_mapping.json below so that
            # conversion is never re-derived by hand in a second place.
            yolo_class_id = dataset.category_labels[annotation["category_id"]] - 1

            # --- COCO box (absolute pixels, top-left corner) -> YOLO box (normalized, center) ---
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            lines.append(
                f"{yolo_class_id} {x_center:.6f} {y_center:.6f} {w / width:.6f} {h / height:.6f}"
            )

        # An image with zero valid boxes still gets an (empty) label file: YOLO
        # treats a missing label file as an error, but an empty one as "no objects
        # here", which is a real and useful signal, not an omission.
        label_path = labels_dir / f"{image_id}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")

    return len(dataset.images)


def write_data_yaml(output_dir: Path, label_names: dict[int, str]) -> None:
    """Write the Ultralytics dataset config, class names 0-indexed and sorted."""
    # Same -1 shift as above, applied to the name lookup so data.yaml's class
    # ordering matches what convert_split actually wrote into the label files.
    names_lines = "\n".join(
        f"  {label - 1}: {name}" for label, name in sorted(label_names.items())
    )
    content = (
        f"path: {output_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/validation\n"
        f"names:\n{names_lines}\n"
    )
    (output_dir / "data.yaml").write_text(content, encoding="utf-8")


def write_class_mapping(
    output_dir: Path, category_labels: dict[int, int], label_names: dict[int, str]
) -> None:
    """Persist category_id -> {yolo_class_id, torchvision_label, name}.

    This is the single source of truth for the class-numbering shift: the Phase 2
    evaluation wrapper reads this file back to map YOLO's 0-indexed predictions to
    the 1-indexed labels LocoDataset's ground truth uses, instead of re-deriving
    the same -1/+1 arithmetic in a second place where it could drift out of sync.
    """
    mapping = {
        str(category_id): {
            "yolo_class_id": torchvision_label - 1,
            "torchvision_label": torchvision_label,
            "name": label_names[torchvision_label],
        }
        for category_id, torchvision_label in category_labels.items()
    }
    (output_dir / "class_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")


def convert(raw_dir: Path, output_dir: Path) -> None:
    """Convert LOCO subsets 2, 3, 5 (train + validation splits) to YOLO format at ``output_dir``."""
    # split="train" and split="validation" both draw only from subsets 2, 3, 5
    # (see dataset.py's DEVELOPMENT_FILES) and apply the same every-5th-image
    # holdout the baseline uses, so this converter can never leak subsets 1/4.
    train_dataset = LocoDataset(raw_dir, split="train")
    validation_dataset = LocoDataset(raw_dir, split="validation")
    if train_dataset.category_labels != validation_dataset.category_labels:
        raise ValueError("Training and validation splits define different categories")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_count = convert_split(train_dataset, output_dir, "train")
    validation_count = convert_split(validation_dataset, output_dir, "validation")
    write_data_yaml(output_dir, train_dataset.label_names)
    write_class_mapping(output_dir, train_dataset.category_labels, train_dataset.label_names)

    print(f"Converted {train_count} training images and {validation_count} validation images.")
    print(f"YOLO dataset written to {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset_yolo"),
        help="Where to write the YOLO-format dataset (images/, labels/, data.yaml).",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    convert(Path(config["data"]["raw_dir"]), args.output)


if __name__ == "__main__":
    main()
