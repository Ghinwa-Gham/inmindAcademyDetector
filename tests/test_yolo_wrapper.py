# Overall idea: verify YoloDetector's own translation logic (parameter
# registration, image format conversion, class-number remapping, empty
# detections) using a small fake stand-in for ultralytics.YOLO, so these tests
# need neither the real ultralytics package nor any network access. The real
# end-to-end smoke test (a genuinely trained YOLO model, real inference) is a
# separate, later verification step once the dataset and dependencies are in
# place; these tests only check the code this project actually wrote.

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from models.yolo_wrapper import YoloDetector


class _FakeBoxes:
    def __init__(self, xyxy: Tensor, cls: Tensor, conf: Tensor) -> None:
        self.xyxy = xyxy
        self.cls = cls
        self.conf = conf


class _FakeResult:
    def __init__(self, boxes: _FakeBoxes) -> None:
        self.boxes = boxes


class _FakeYolo:
    """Stand-in for ultralytics.YOLO: a tiny real nn.Module plus a scripted predict()."""

    def __init__(self, results: list[_FakeResult]) -> None:
        # A real, small nn.Module with a known parameter count, so tests can
        # confirm YoloDetector.parameters() actually sees these weights rather
        # than silently reporting zero (the exact bug the wrapper design avoids).
        self.model = nn.Linear(in_features=4, out_features=2)
        self._results = results
        self.last_predict_call: dict | None = None

    def predict(
        self, source: list[np.ndarray], conf: float, device: torch.device, verbose: bool
    ) -> list[_FakeResult]:
        self.last_predict_call = {
            "source": source,
            "conf": conf,
            "device": device,
            "verbose": verbose,
        }
        return self._results


def write_class_mapping(path: Path) -> None:
    # Same shape scripts/convert_to_yolo.py writes: category_id -> details.
    mapping = {
        "10": {"yolo_class_id": 0, "torchvision_label": 1, "name": "pallet"},
        "20": {"yolo_class_id": 1, "torchvision_label": 2, "name": "cart"},
    }
    path.write_text(json.dumps(mapping), encoding="utf-8")


def make_image(height: int = 8, width: int = 10) -> Tensor:
    return torch.rand(3, height, width)


def test_registers_underlying_network_parameters_not_zero(tmp_path: Path) -> None:
    mapping_path = tmp_path / "class_mapping.json"
    write_class_mapping(mapping_path)
    fake_yolo = _FakeYolo(results=[])

    wrapper = YoloDetector(fake_yolo, mapping_path)

    # nn.Linear(4, 2) has 4*2 weights + 2 biases = 10 parameters. If the wrapper
    # only stored the fake YOLO wrapper object (not its real nn.Module), this
    # would incorrectly come out as 0.
    total_params = sum(p.numel() for p in wrapper.parameters())
    assert total_params == 10


def test_maps_yolo_class_ids_back_to_loco_labels(tmp_path: Path) -> None:
    mapping_path = tmp_path / "class_mapping.json"
    write_class_mapping(mapping_path)
    result = _FakeResult(
        _FakeBoxes(
            xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
            cls=torch.tensor([0.0, 1.0]),  # yolo class ids
            conf=torch.tensor([0.9, 0.5]),
        )
    )
    fake_yolo = _FakeYolo(results=[result])
    wrapper = YoloDetector(fake_yolo, mapping_path)

    predictions = wrapper.forward([make_image()])

    assert len(predictions) == 1
    # yolo class 0 -> torchvision label 1 ("pallet"), yolo class 1 -> label 2 ("cart"),
    # the exact inverse of the -1 shift scripts/convert_to_yolo.py applies.
    assert predictions[0]["labels"].tolist() == [1, 2]
    assert predictions[0]["boxes"].tolist() == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    # approx, not exact equality: 0.9 has no exact float32 representation, so
    # the tensor stores the nearest representable value, not the literal 0.9.
    assert predictions[0]["scores"].tolist() == pytest.approx([0.9, 0.5])


def test_empty_detections_produce_empty_prediction_tensors(tmp_path: Path) -> None:
    mapping_path = tmp_path / "class_mapping.json"
    write_class_mapping(mapping_path)
    empty_result = _FakeResult(
        _FakeBoxes(
            xyxy=torch.zeros((0, 4)),
            cls=torch.zeros((0,)),
            conf=torch.zeros((0,)),
        )
    )
    fake_yolo = _FakeYolo(results=[empty_result])
    wrapper = YoloDetector(fake_yolo, mapping_path)

    predictions = wrapper.forward([make_image()])

    assert predictions[0]["boxes"].shape == (0, 4)
    assert predictions[0]["labels"].shape == (0,)
    assert predictions[0]["scores"].shape == (0,)


def test_images_are_converted_to_uint8_hwc_numpy_before_predict(tmp_path: Path) -> None:
    mapping_path = tmp_path / "class_mapping.json"
    write_class_mapping(mapping_path)
    fake_yolo = _FakeYolo(results=[])
    wrapper = YoloDetector(fake_yolo, mapping_path)

    wrapper.forward([make_image(height=8, width=10)])

    assert fake_yolo.last_predict_call is not None
    (converted_image,) = fake_yolo.last_predict_call["source"]
    # Height, width, channels (not channels, height, width): the layout
    # Ultralytics' documented numpy-image input path expects.
    assert converted_image.shape == (8, 10, 3)
    assert converted_image.dtype == np.uint8
    assert converted_image.min() >= 0 and converted_image.max() <= 255


def test_confidence_threshold_defaults_far_below_display_default(tmp_path: Path) -> None:
    mapping_path = tmp_path / "class_mapping.json"
    write_class_mapping(mapping_path)
    fake_yolo = _FakeYolo(results=[])
    wrapper = YoloDetector(fake_yolo, mapping_path)

    wrapper.forward([make_image()])

    # mAP needs the full precision-recall curve; a display-style ~0.25 cutoff
    # here would silently discard predictions the metric needs to see.
    assert fake_yolo.last_predict_call["conf"] < 0.01
