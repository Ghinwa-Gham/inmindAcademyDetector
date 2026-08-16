# Overall idea: build a small, fake LOCO dataset directly on disk (synthetic images
# with hand-picked, known boxes), run the real converter on it, then check the
# output against numbers worked out by hand. This lets the converter's logic be
# verified without downloading or waiting on the real ~700MB LOCO archive.

import json
from pathlib import Path
from typing import Literal

from PIL import Image

from dataset import LocoDataset
from scripts.convert_to_yolo import convert


def write_subset(
    root: Path,
    filename: str,
    subset: int,
    image_specs: list[tuple[int, str, int, int]],
    annotations: list[dict],
) -> None:
    """Write an annotation file into ``root/rgb`` and its images into ``root/subset-N``.

    Mirrors tests/test_dataset.py's fixture helper so both test files build LOCO
    layouts the same way, without importing across test modules.
    """
    images = []
    for image_id, relative_path, width, height in image_specs:
        image_path = root / f"subset-{subset}" / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (width, height), color=(255, 128, 0)).save(image_path)
        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "path": f"/dataset/subset-{subset}/{relative_path}",
                "width": width,
                "height": height,
            }
        )
    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 20, "name": "cart"}, {"id": 10, "name": "pallet"}],
    }
    annotations_dir = root / "rgb"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    (annotations_dir / filename).write_text(json.dumps(coco), encoding="utf-8")


def make_loco_layout(tmp_path: Path) -> None:
    # Five images in subset 2, one every fifth (image_index 0) becomes validation.
    write_subset(
        tmp_path,
        "loco-sub2-v1-train.json",
        2,
        [
            (1, "val.png", 10, 10),  # index 0 -> validation
            (2, "train-a.png", 10, 10),  # index 1 -> train, has 2 boxes
            (3, "train-b.png", 10, 10),  # index 2 -> train, no boxes (empty label)
        ],
        [
            # category_id 10 (sorted first -> torchvision label 1 -> yolo class 0)
            # bbox [x, y, w, h] = [2, 2, 4, 4]: center (4, 4), normalized on a
            # 10x10 image -> 0.4, 0.4, 0.4, 0.4
            {"id": 1, "image_id": 2, "category_id": 10, "bbox": [2, 2, 4, 4]},
            # category_id 20 (sorted second -> torchvision label 2 -> yolo class 1)
            # bbox [0, 0, 5, 2]: center (2.5, 1), normalized -> 0.25, 0.1, 0.5, 0.2
            {"id": 2, "image_id": 2, "category_id": 20, "bbox": [0, 0, 5, 2]},
            # degenerate box (zero height): must be dropped, same filter as LocoDataset
            {"id": 3, "image_id": 3, "category_id": 10, "bbox": [1, 1, 3, 0]},
            # crowd annotation: must be dropped
            {"id": 4, "image_id": 3, "category_id": 10, "bbox": [1, 1, 3, 3], "iscrowd": 1},
        ],
    )
    write_subset(tmp_path, "loco-sub3-v1-train.json", 3, [(1, "empty.png", 5, 4)], [])
    write_subset(tmp_path, "loco-sub5-v1-train.json", 5, [], [])
    write_subset(tmp_path, "loco-sub1-v1-val.json", 1, [(1, "test-one.png", 5, 4)], [])
    write_subset(tmp_path, "loco-sub4-v1-val.json", 4, [(1, "test-four.png", 5, 4)], [])


def _converted_id_for(
    tmp_path: Path, split: Literal["train", "validation", "test"], filename: str
) -> int:
    """Return the id the converter actually used for ``filename`` within ``split``.

    LocoDataset.__init__ reassigns its own sequential ids per split
    (``image_id = len(self.images) + 1``), independent of the original id in
    the source COCO JSON, exactly the id scripts/convert_to_yolo.py names its
    output files after. A test that hardcodes an assumed id (as an earlier
    version of this file did) silently checks the wrong file whenever that
    reassignment does not happen to line up with the original id, which is
    exactly the bug caught here: look the real id up the same way the
    converter does, instead of assuming it.
    """
    dataset = LocoDataset(tmp_path, split=split)
    for image_id, path in dataset.image_paths.items():
        if path.name == filename:
            return image_id
    raise AssertionError(f"{filename} not found in the {split} split")


# Checks the core math: COCO's absolute [x, y, width, height] boxes get turned
# into YOLO's normalized [x_center, y_center, width, height] boxes, using two
# boxes whose expected output was calculated by hand in the comments above.
def test_converts_boxes_to_normalized_yolo_coordinates(tmp_path: Path) -> None:
    make_loco_layout(tmp_path)
    output_dir = tmp_path / "yolo"

    convert(tmp_path, output_dir)

    image_id = _converted_id_for(tmp_path, "train", "train-a.png")
    label_path = output_dir / "labels" / "train" / f"{image_id}.txt"
    lines = label_path.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "0 0.400000 0.400000 0.400000 0.400000",
        "1 0.250000 0.100000 0.500000 0.200000",
    ]


# Checks that "bad" boxes (zero-size, or marked as a crowd region) are skipped
# the same way LocoDataset.__getitem__ already skips them, and that an image
# left with zero valid boxes still gets an empty label file rather than none:
# YOLO treats a missing file as an error but an empty one as a valid "no objects".
def test_degenerate_and_crowd_boxes_are_dropped_leaving_empty_label(tmp_path: Path) -> None:
    make_loco_layout(tmp_path)
    output_dir = tmp_path / "yolo"

    convert(tmp_path, output_dir)

    # train-b.png only had a zero-height box and a crowd box, both invalid;
    # the label file must still exist (YOLO treats a missing file as an error)
    # but be empty (YOLO treats an empty file as "no objects").
    image_id = _converted_id_for(tmp_path, "train", "train-b.png")
    label_path = output_dir / "labels" / "train" / f"{image_id}.txt"
    assert label_path.is_file()
    assert label_path.read_text(encoding="utf-8") == ""


# Checks the rule-compliance guarantee: the converter must send the same images
# to train vs validation as LocoDataset itself does, since re-deriving a second
# split independently would risk drifting from the every-5th-image holdout the
# baseline uses, and could accidentally leak validation images into training.
def test_validation_split_matches_loco_dataset_exactly(tmp_path: Path) -> None:
    make_loco_layout(tmp_path)
    output_dir = tmp_path / "yolo"

    convert(tmp_path, output_dir)

    reference_train = LocoDataset(tmp_path, split="train")
    reference_validation = LocoDataset(tmp_path, split="validation")

    train_labels = list((output_dir / "labels" / "train").glob("*.txt"))
    validation_labels = list((output_dir / "labels" / "validation").glob("*.txt"))
    assert len(train_labels) == len(reference_train)
    assert len(validation_labels) == len(reference_validation)


# Checks that images are linked, not duplicated: LOCO's real images are large
# (700MB+ total), so the converter must point at the originals via a symlink
# (a filesystem shortcut) rather than copying the bytes into a second location.
def test_images_are_symlinked_not_copied(tmp_path: Path) -> None:
    make_loco_layout(tmp_path)
    output_dir = tmp_path / "yolo"

    convert(tmp_path, output_dir)

    image_id = _converted_id_for(tmp_path, "train", "train-a.png")
    linked_image = output_dir / "images" / "train" / f"{image_id}.png"
    assert linked_image.is_symlink()
    assert linked_image.resolve() == (tmp_path / "subset-2" / "train-a.png").resolve()


# Checks the class-numbering shift: LocoDataset numbers classes 1..N (0 is
# background), YOLO numbers them 0..N-1 (no background class). Getting this
# wrong later, in the Phase 2 evaluation wrapper, would silently score every
# prediction as the wrong class, so the mapping is pinned down and tested here.
def test_class_mapping_shifts_torchvision_labels_to_zero_indexed_yolo_ids(tmp_path: Path) -> None:
    make_loco_layout(tmp_path)
    output_dir = tmp_path / "yolo"

    convert(tmp_path, output_dir)

    mapping = json.loads((output_dir / "class_mapping.json").read_text(encoding="utf-8"))
    # category_id 10 ("pallet") sorts first -> torchvision label 1 -> yolo class 0.
    # category_id 20 ("cart") sorts second -> torchvision label 2 -> yolo class 1.
    assert mapping["10"] == {"yolo_class_id": 0, "torchvision_label": 1, "name": "pallet"}
    assert mapping["20"] == {"yolo_class_id": 1, "torchvision_label": 2, "name": "cart"}


# Checks that the Ultralytics config file (data.yaml) that will actually drive
# training lists class names in the same 0-indexed order used inside the label
# files themselves, so training reads the right name for the right class id.
def test_data_yaml_lists_zero_indexed_class_names(tmp_path: Path) -> None:
    make_loco_layout(tmp_path)
    output_dir = tmp_path / "yolo"

    convert(tmp_path, output_dir)

    data_yaml = (output_dir / "data.yaml").read_text(encoding="utf-8")
    assert "0: pallet" in data_yaml
    assert "1: cart" in data_yaml
    assert "train: images/train" in data_yaml
    assert "val: images/validation" in data_yaml
