"""Train the winning YOLO model: yolov8n with heavier HSV augmentation.

Reproduces the exact recipe recorded in this run's own
``runs/detect/yolov8n_heavyaug/args.yaml`` after training, so the repository
can regenerate the reported result from a clean clone rather than only from a
gitignored checkpoint. Requires ``scripts/convert_to_yolo.py`` to have already
been run (writes ``dataset_yolo/data.yaml``), and the ``ultralytics``
dependency from ``pyproject.toml``.

Every non-default value below (epochs, batch, hsv_*, seed, cos_lr, ...) is
copied verbatim from that recorded args.yaml; anything not listed here is an
Ultralytics default, not a choice made for this project.
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset_yolo/data.yaml"),
        help="Written by scripts/convert_to_yolo.py.",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="Starting checkpoint.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="mps", help="'mps' (Apple Silicon), 'cuda', or 'cpu'.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=Path("runs/detect"))
    parser.add_argument("--name", default="yolov8n_heavyaug")
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"{args.data} not found; run scripts/convert_to_yolo.py first.")

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        deterministic=True,
        optimizer="auto",
        cos_lr=True,
        save_period=5,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        verbose=False,
        # Heavier-than-default HSV augmentation: this project's only deliberate
        # deviation from Ultralytics' defaults (hsv_h=0.015, hsv_s=0.7, hsv_v=0.4),
        # found to improve accuracy at zero cost to parameters or GFLOPs
        # (see research/heavy_augmentation_results.md).
        hsv_h=0.03,
        hsv_s=0.95,
        hsv_v=0.7,
    )

    best_weights = args.project / args.name / "weights" / "best.pt"
    print(f"[done] best weights: {best_weights}")
    print(
        "Score them with: .venv/bin/python validate_yolo.py "
        f"--weights {best_weights} --class-mapping dataset_yolo/class_mapping.json"
    )


if __name__ == "__main__":
    main()
