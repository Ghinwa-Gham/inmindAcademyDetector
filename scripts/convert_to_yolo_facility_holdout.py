"""Convert LOCO to YOLO format with one whole facility held out for validation.

Diagnostic tool, not part of the main pipeline: LOCO's five subsets are each a
distinct physical warehouse facility (established during this project's
research phase). The standard converter (scripts/convert_to_yolo.py) pools
subsets 2, 3, and 5 together and holds out every 5th image by position, so its
validation images come from the SAME facilities as training, just different
photos. That never tests whether a model generalizes to an unfamiliar
facility, which is exactly what the reserved subsets 1 and 4 test, and exactly
the gap that produced good validation scores but weak final-evaluation scores
for some other students working on this same assignment.

This script instead trains on two of the three permitted subsets and
validates on the ENTIRE third subset, so not one image from the held-out
facility appears during training. Still only ever touches subsets 2, 3, 5;
never subsets 1 or 4. Reuses convert_split/write_data_yaml/write_class_mapping
from the main converter unchanged, so the box-normalization and class-mapping
logic exists in exactly one tested place.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from scripts.convert_to_yolo import convert_split, write_class_mapping, write_data_yaml
from utils.config import load_config

# Mirrors dataset.py's own filenames; duplicated rather than imported since
# dataset.py groups all three together with no per-subset access point.
SUBSET_FILENAMES = {
    2: "loco-sub2-v1-train.json",
    3: "loco-sub3-v1-train.json",
    5: "loco-sub5-v1-train.json",
}
LOCO_ARCHIVE_ROOT = "/dataset"


@dataclass
class _FacilitySplit:
    """Minimal stand-in for LocoDataset: convert_split only ever touches these
    four attributes, so this satisfies it without needing dataset.py's own
    every-5th-image validation logic, which does not apply to this experiment.
    """

    images: list[dict]
    image_paths: dict[int, Path]
    annotations: dict[int, list[dict]]
    category_labels: dict[int, int]
    label_names: dict[int, str]


def _load_subset_files(raw_dir: Path, filenames: list[str]) -> _FacilitySplit:
    """Load and combine one or more LOCO per-subset COCO JSON files in full.

    No validation carve-out here: every image loaded is included. Mirrors
    LocoDataset's own conventions exactly (sequential id reassignment starting
    at 1, categories sorted and re-labeled 1..N) so results stay consistent
    with the rest of the project.
    """
    images: list[dict] = []
    image_paths: dict[int, Path] = {}
    annotations: dict[int, list[dict]] = {}
    categories: list[dict] | None = None

    for filename in filenames:
        data = json.loads((raw_dir / "rgb" / filename).read_text(encoding="utf-8"))
        subset_categories = sorted(data["categories"], key=lambda category: category["id"])
        if categories is None:
            categories = subset_categories
        elif subset_categories != categories:
            raise ValueError(f"Category definitions differ in {filename}")

        source_image_ids = {image["id"] for image in data["images"]}
        image_id_map: dict[int, int] = {}
        for image in data["images"]:
            new_id = len(images) + 1
            image_id_map[image["id"]] = new_id
            images.append({**image, "id": new_id})
            image_paths[new_id] = raw_dir / Path(image["path"]).relative_to(LOCO_ARCHIVE_ROOT)

        for annotation in data["annotations"]:
            if annotation["image_id"] not in source_image_ids:
                raise ValueError(
                    f"Annotation {annotation.get('id')} references an unknown image in {filename}"
                )
            new_id = image_id_map.get(annotation["image_id"])
            if new_id is None:
                continue
            annotations.setdefault(new_id, []).append({**annotation, "image_id": new_id})

    assert categories is not None
    category_labels = {category["id"]: label for label, category in enumerate(categories, start=1)}
    label_names = {label: category["name"] for label, category in enumerate(categories, start=1)}
    return _FacilitySplit(images, image_paths, annotations, category_labels, label_names)


def convert(raw_dir: Path, output_dir: Path, held_out_subset: int) -> None:
    if held_out_subset not in SUBSET_FILENAMES:
        raise ValueError(f"held_out_subset must be one of {sorted(SUBSET_FILENAMES)}")

    train_subsets = [subset for subset in SUBSET_FILENAMES if subset != held_out_subset]
    train_split = _load_subset_files(raw_dir, [SUBSET_FILENAMES[s] for s in train_subsets])
    holdout_split = _load_subset_files(raw_dir, [SUBSET_FILENAMES[held_out_subset]])

    if train_split.category_labels != holdout_split.category_labels:
        raise ValueError("Category definitions differ between train and held-out subsets")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_count = convert_split(train_split, output_dir, "train")
    validation_count = convert_split(holdout_split, output_dir, "validation")
    write_data_yaml(output_dir, train_split.label_names)
    write_class_mapping(output_dir, train_split.category_labels, train_split.label_names)

    print(
        f"Facility-holdout conversion: trained on subsets {train_subsets} "
        f"({train_count} images), held out subset {held_out_subset} entirely "
        f"for validation ({validation_count} images)."
    )
    print(f"YOLO dataset written to {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--held-out-subset",
        type=int,
        required=True,
        choices=sorted(SUBSET_FILENAMES),
        help="Which subset (facility) to exclude entirely from training and use as validation.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    convert(Path(config["data"]["raw_dir"]), args.output, args.held_out_subset)


if __name__ == "__main__":
    main()
