# Overall idea: verify that the facility-held-out converter genuinely excludes
# every image from the held-out subset from training, and includes every one
# of its images in validation, using a small synthetic LOCO layout so this
# does not depend on the real dataset.

import json
from pathlib import Path

from PIL import Image

from scripts.convert_to_yolo_facility_holdout import convert


def _write_subset(
    root: Path, filename: str, subset: int, num_images: int, num_annotations: int
) -> None:
    images = []
    for i in range(1, num_images + 1):
        relative_path = f"img{i}.png"
        image_path = root / f"subset-{subset}" / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (10, 10), color=(255, 128, 0)).save(image_path)
        images.append(
            {
                "id": i,
                "file_name": relative_path,
                "path": f"/dataset/subset-{subset}/{relative_path}",
                "width": 10,
                "height": 10,
            }
        )
    annotations = [
        {"id": i, "image_id": ((i - 1) % num_images) + 1, "category_id": 10, "bbox": [1, 1, 2, 2]}
        for i in range(1, num_annotations + 1)
    ]
    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 20, "name": "cart"}, {"id": 10, "name": "pallet"}],
    }
    annotations_dir = root / "rgb"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    (annotations_dir / filename).write_text(json.dumps(coco), encoding="utf-8")


def _make_layout(tmp_path: Path) -> None:
    _write_subset(tmp_path, "loco-sub2-v1-train.json", 2, num_images=3, num_annotations=3)
    _write_subset(tmp_path, "loco-sub3-v1-train.json", 3, num_images=2, num_annotations=2)
    _write_subset(tmp_path, "loco-sub5-v1-train.json", 5, num_images=4, num_annotations=4)


def test_held_out_subset_images_never_appear_in_training(tmp_path: Path) -> None:
    _make_layout(tmp_path)
    output_dir = tmp_path / "yolo_holdout"

    convert(tmp_path, output_dir, held_out_subset=5)

    train_images = list((output_dir / "images" / "train").iterdir())
    validation_images = list((output_dir / "images" / "validation").iterdir())
    # subsets 2 (3 images) + 3 (2 images) = 5 training images; subset 5's 4
    # images all land in validation, none of them in training.
    assert len(train_images) == 5
    assert len(validation_images) == 4
    train_sources = {p.resolve() for p in train_images}
    subset5_sources = {(tmp_path / "subset-5" / f"img{i}.png").resolve() for i in range(1, 5)}
    assert train_sources.isdisjoint(subset5_sources)


def test_different_held_out_subset_changes_the_split_sizes(tmp_path: Path) -> None:
    _make_layout(tmp_path)
    output_dir = tmp_path / "yolo_holdout"

    convert(tmp_path, output_dir, held_out_subset=2)

    # Holding out subset 2 (3 images) instead: training becomes subsets 3+5
    # (2 + 4 = 6 images), validation becomes subset 2's 3 images.
    train_images = list((output_dir / "images" / "train").iterdir())
    validation_images = list((output_dir / "images" / "validation").iterdir())
    assert len(train_images) == 6
    assert len(validation_images) == 3


def test_rejects_invalid_held_out_subset(tmp_path: Path) -> None:
    _make_layout(tmp_path)
    try:
        convert(tmp_path, tmp_path / "yolo_holdout", held_out_subset=1)
        raised = False
    except ValueError:
        raised = True
    assert raised, "subset 1 is never a valid held-out choice (it is reserved for final evaluation)"
