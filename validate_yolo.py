"""Score a YOLO checkpoint on the subset 2/3/5 validation holdout, for comparing candidates.

Deliberately separate from eval_yolo.py, which is reserved for the one-time
final evaluation on subsets 1 and 4. Mixing the two into one script with a
--split flag risked making it too easy to accidentally point the "final"
script at the wrong split, or to blur the fact that this validation-holdout
scoring can be run as many times as needed while comparing architectures,
whereas the subsets 1/4 evaluation must only ever be run once. Reuses the
exact same frozen metrics/ functions as eval_yolo.py and eval.py.
"""

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from dataset import LocoDataset, collate_fn
from metrics.accuracy import compute_map50
from metrics.efficiency import count_parameters, measure_gflops
from models.yolo_wrapper import YoloDetector, load_yolo
from utils.config import load_config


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
        "default is 640). A mismatched resolution measurably lowers mAP@0.5.",
    )
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Weights file not found: {args.weights}")
    if not args.class_mapping.is_file():
        parser.error(f"Class mapping not found: {args.class_mapping}")

    config: dict[str, Any] = load_config(args.config)
    data = config["data"]
    # split="validation": the every-5th-image holdout carved from subsets 2, 3,
    # 5. Never subsets 1 or 4, those are reserved for eval_yolo.py alone.
    dataset = LocoDataset(Path(data["raw_dir"]), split="validation")
    loader = DataLoader(
        dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["train"]["num_workers"],
        collate_fn=collate_fn,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = YoloDetector(load_yolo(args.weights), args.class_mapping, imgsz=args.imgsz)
    model.to(device)

    sample_CHW = dataset[0][0]
    map50 = compute_map50(model, loader, device)
    parameters, _ = count_parameters(model)
    gflops = measure_gflops(model, sample_CHW, device)

    print(f"imgsz:                  {args.imgsz}")
    print(f"validation mAP@0.5:     {map50:.4f}")
    print(f"parameters:             {parameters:,} ({parameters / 1e6:.2f} M)")
    print(f"GFLOPs per image:       {gflops:.3f}")


if __name__ == "__main__":
    main()
