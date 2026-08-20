"""Evaluate a fine-tuned YOLO detector using the project's unmodified grading functions.

Mirrors eval.py exactly, only swapping how the model is constructed: eval.py
builds the torchvision baseline via models.baseline.create_model, this script
builds a YOLO model and wraps it with models.yolo_wrapper.YoloDetector so it
speaks the same list[Tensor] -> list[dict] interface. Everything downstream,
the dataset (still LocoDataset's own split="test", subsets 1 and 4 only), and
every metrics/ function called, is identical to eval.py and never modified.
"""

import argparse
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from dataset import LocoDataset, collate_fn
from metrics.accuracy import compute_map50
from metrics.efficiency import count_parameters, measure_gflops
from models.yolo_wrapper import YoloDetector, load_yolo
from utils.config import load_config


def synchronize(device: torch.device) -> None:
    """Wait for pending CUDA operations."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def measure_latency_ms(model: nn.Module, sample_CHW: Tensor, device: torch.device) -> float:
    """Return median batch-size-one latency in milliseconds over 10 runs after two warmups."""
    model.eval()
    for _ in range(2):
        model([sample_CHW])
    timings_ms = []
    for _ in range(10):
        synchronize(device)
        start = time.perf_counter()
        model([sample_CHW])
        synchronize(device)
        timings_ms.append((time.perf_counter() - start) * 1000)

    return statistics.median(timings_ms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, required=True, help="Trained YOLO checkpoint (a .pt file)."
    )
    parser.add_argument(
        "--class-mapping",
        type=Path,
        default=Path("dataset_yolo/class_mapping.json"),
        help="class_mapping.json written by scripts/convert_to_yolo.py.",
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Must match the resolution the checkpoint was trained at (Ultralytics' own "
        "default is 640). A mismatched resolution measurably lowers mAP@0.5: verified "
        "directly for this project's imgsz=960 checkpoint, which scores 0.4651 at 640 "
        "but 0.5225 at its trained 960.",
    )
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Weights file not found: {args.weights}")
    if not args.class_mapping.is_file():
        parser.error(f"Class mapping not found: {args.class_mapping}")

    config: dict[str, Any] = load_config(args.config)
    data = config["data"]
    # Same split="test" as eval.py: LocoDataset resolves this to subsets 1 and
    # 4 only, the ones the project rules reserve for this one-time evaluation.
    dataset = LocoDataset(Path(data["raw_dir"]), split="test")
    loader = DataLoader(
        dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["train"]["num_workers"],
        collate_fn=collate_fn,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load_yolo() loads the trained weights itself; unlike the torchvision
    # baseline there is no separate load_state_dict step here.
    model = YoloDetector(load_yolo(args.weights), args.class_mapping, imgsz=args.imgsz)
    model.to(device)

    # Both efficiency numbers use the same fixed test image so submissions compare.
    sample_CHW = dataset[0][0]
    map50 = compute_map50(model, loader, device)
    latency = measure_latency_ms(model, sample_CHW.to(device), device)
    parameters, trainable = count_parameters(model)
    gflops = measure_gflops(model, sample_CHW, device)

    print(f"imgsz:                  {args.imgsz}")
    print(f"mAP@0.5:                {map50:.4f}")
    print(f"parameters:             {parameters:,} ({parameters / 1e6:.2f} M)")
    print(f"  of which trainable:   {trainable:,}")
    print(f"GFLOPs per image:       {gflops:.3f}")
    print(f"median batch-1 latency: {latency:.2f} ms ({device}) - machine-dependent, not graded")


if __name__ == "__main__":
    main()
