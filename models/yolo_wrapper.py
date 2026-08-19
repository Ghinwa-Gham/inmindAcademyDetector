"""Bridge a trained Ultralytics YOLO model to this project's evaluation harness.

The grading code (metrics/accuracy.py, metrics/efficiency.py) was built around
torchvision's detection model convention: ``model(list[Tensor]) -> list[dict]``,
each dict holding ``boxes`` (absolute xyxy), ``labels``, and ``scores``. The
project rules forbid modifying that grading code. A YOLO model speaks a
different format, so ``YoloDetector`` translates between the two without
changing what either side actually measures: it adds no parameters, performs
one clean forward pass per call, and relays YOLO's real predictions faithfully.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from torch import Tensor, nn


class _Boxes(Protocol):
    xyxy: Tensor
    cls: Tensor
    conf: Tensor


class _Result(Protocol):
    boxes: _Boxes


class _YoloLike(Protocol):
    """The subset of ultralytics.YOLO's interface this wrapper actually uses.

    Defined as a Protocol (a structural interface, not a base class to inherit
    from) so tests can substitute a small fake object instead of a real
    ultralytics.YOLO instance, without needing the ultralytics package or any
    network access.
    """

    model: nn.Module

    def predict(
        self,
        source: list[np.ndarray],
        conf: float,
        device: torch.device,
        imgsz: int,
        verbose: bool,
    ) -> list[_Result]: ...


def load_yolo(weights_path: str | Path) -> _YoloLike:
    """Load a trained Ultralytics YOLO model. Isolated here so tests can avoid it."""
    from ultralytics import YOLO

    return YOLO(str(weights_path))


class YoloDetector(nn.Module):
    """Wrap a trained YOLO model to match torchvision's detection model interface."""

    def __init__(
        self,
        yolo: _YoloLike,
        class_mapping_path: str | Path,
        confidence_threshold: float = 0.001,
        imgsz: int = 640,
    ) -> None:
        super().__init__()

        # --- A second, more serious version of the same trap ---
        # ultralytics.YOLO (as of 8.4.x) IS itself an nn.Module subclass, not the
        # plain wrapper object it used to be. A plain `self._yolo = yolo` would
        # therefore be auto-registered by nn.Module.__setattr__ as a real
        # submodule (isinstance(yolo, Module) is true). That is actively
        # dangerous, not just redundant: Ultralytics deliberately overrides
        # `.train()` on their class to mean "run a full training loop", not
        # PyTorch's normal "switch to training mode". Calling this wrapper's
        # own .eval() (which recurses into every registered child and calls
        # .train(False) on it) would then silently kick off a real, unwanted
        # Ultralytics training run on `self._yolo` instead of just flipping an
        # evaluation flag. This actually happened during this project's first
        # local training sweep (see the implementation report). object.__setattr__
        # bypasses nn.Module's auto-registration entirely, so `_yolo` is stored
        # as a plain attribute no matter what class it turns out to be.
        object.__setattr__(self, "_yolo", yolo)

        # --- Parameter-counting trap (the original, milder version) ---
        # Even setting the trap above aside, metrics/efficiency.py's
        # count_parameters relies on model.parameters() seeing every real
        # weight. The actual network (exposed via `yolo.model`, the same object
        # ultralytics runs inference through) is registered as a real submodule
        # here explicitly, rather than relying on `self._yolo` for that (which
        # is now deliberately unregistered per the fix above).
        self.network = yolo.model

        # confidence_threshold is deliberately far below the usual ~0.25 display
        # default: computing mAP needs the full precision-recall curve, including
        # low-confidence predictions, so filtering them out here would silently
        # understate the graded accuracy rather than reflect the model's real curve.
        self.confidence_threshold = confidence_threshold

        # Must match the resolution the checkpoint was trained at: a model
        # trained at one size and evaluated at another scores worse than either
        # a matched 640 or matched training resolution (verified directly for
        # this project's imgsz=960 model: 0.4651 at 640 vs 0.5225 at 960 on the
        # identical checkpoint). Defaults to Ultralytics' own default so every
        # checkpoint scored before this option existed remains reproducible
        # without passing anything new.
        self.imgsz = imgsz

        # --- Class numbering shift: YOLO (0-indexed) -> LocoDataset (1-indexed, 0=background) ---
        # class_mapping.json is written by scripts/convert_to_yolo.py and is the
        # single source of truth for this shift; reading it back here (rather than
        # hardcoding a "+1") guarantees training and evaluation can never disagree
        # about which YOLO class id corresponds to which LOCO label.
        mapping = json.loads(Path(class_mapping_path).read_text(encoding="utf-8"))
        self.yolo_to_torchvision_label: dict[int, int] = {
            entry["yolo_class_id"]: entry["torchvision_label"] for entry in mapping.values()
        }

    @torch.no_grad()
    def forward(self, images: list[Tensor]) -> list[dict[str, Tensor]]:
        device = next(self.network.parameters()).device

        # --- Tensor -> numpy conversion ---
        # Ultralytics documents automatic letterbox-resize-then-rescale-back-to-
        # original-size handling for numpy/PIL inputs, but not for raw torch
        # tensors passed directly. Converting here (0-1 float -> 0-255 uint8,
        # channels-first -> channels-last) keeps this wrapper on that documented,
        # verified path instead of an underdocumented edge case.
        numpy_images = [
            (image_CHW.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
            for image_CHW in images
        ]

        # A single clean forward pass per call, matching what
        # metrics/efficiency.py's GFLOPs tracer expects to see: no test-time
        # augmentation, no repeated passes, so the traced compute cost is
        # exactly YOLO's own one-pass cost, nothing added by this wrapper.
        results = self._yolo.predict(
            numpy_images,
            conf=self.confidence_threshold,
            device=device,
            imgsz=self.imgsz,
            verbose=False,
        )

        predictions: list[dict[str, Tensor]] = []
        for result in results:
            boxes_xyxy = result.boxes.xyxy.cpu()
            yolo_classes = result.boxes.cls.cpu().long().tolist()
            scores = result.boxes.conf.cpu()

            labels = torch.tensor(
                [self.yolo_to_torchvision_label[class_id] for class_id in yolo_classes],
                dtype=torch.int64,
            )

            predictions.append({"boxes": boxes_xyxy, "labels": labels, "scores": scores})

        return predictions
