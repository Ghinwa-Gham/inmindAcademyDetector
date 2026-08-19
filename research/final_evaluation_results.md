# Final One-Time Evaluation on Subsets 1 and 4

Run exactly once, per the project's rules, using the frozen `eval_yolo.py` / `metrics/` functions, on the final selected checkpoint: yolov8n, heavier HSV augmentation, imgsz=960 (`runs/yolov8n_final_960/best.pt`).

| Metric | Baseline (Faster R-CNN) | This model | Beats baseline? |
|---|---|---|---|
| mAP@0.5 | 0.2547 | 0.2494 | No (-0.0053) |
| Parameters | 18,950,729 | 3,006,623 | Yes (6.3x fewer) |
| GFLOPs per image | 23.825 | 10.311 | Yes (2.3x fewer) |
| Median batch-1 latency (informational, not graded) | - | 122.21 ms (CPU) | N/A |

## Honest interpretation

The standard-split (subsets 2/3/5) validation score for this exact checkpoint was 0.5225 mAP@0.5. The real subsets-1/4 test score came back at 0.2494, a drop of 0.2731 (about 52% relative). This is close in magnitude to the facility-holdout generalization gaps measured throughout this project's follow-up experiments (roughly 0.28 to 0.30 for the standard-augmentation facility-holdout checks reported earlier), which is exactly the phenomenon those experiments were built to anticipate: LOCO's five subsets are five physically distinct facilities, and three facilities is not enough visual diversity to guarantee strong transfer to a facility never seen during training. This result is consistent with, not contradictory to, everything found during that investigation.

This project's own facility-holdout-with-heavy-augmentation proxy score for this architecture was 0.16001 (measured at imgsz=640, before the resolution increase to 960 was found and adopted). The real test score, 0.2494, came in higher than that proxy predicted, meaning the proxy, if anything, understated real test performance here rather than overstating it.

The final model beats the baseline decisively on parameters and GFLOPs, but falls just short of the baseline's own mAP@0.5 by 0.0053. This is the honest, real, one-time result; it has not been and will not be re-measured.
