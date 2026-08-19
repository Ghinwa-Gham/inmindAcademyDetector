# Model Soup Experiment

Three copies of the winning architecture trained on each pairwise combination of the permitted subsets (2+3, 3+5, 2+5), then averaged together into one final checkpoint with the same parameter count and GFLOPs as a single model. Validated with the same validate_yolo.py / frozen metrics as every other result in this project.

| Model | Original (single-run) mAP@0.5 | Model-soup mAP@0.5 | Change | Total training time |
|---|---|---|---|---|
| yolov8n | 0.4396 | 0.2542 | -0.1854 | 130.7 min |

## Greedy soup (fix attempt)

Individual component scores: heldout3 (trained on 2+5) = 0.3955, heldout5 (trained on 2+3) = 0.3356, heldout2 (trained on 3+5) = 0.3299.

Greedy result: ['heldout3'], mAP@0.5 = 0.3955 (versus the original single-run yolov8n's 0.4396, and the naive 3-way average's 0.2542).

## Soup components scored on their own unseen facility

Each component evaluated on the one subset excluded from its own training data (Ultralytics internal mAP, not the frozen project metric; never touches subsets 1/4).

| Component | Trained on | Unseen facility | mAP@0.5 (unseen) | mAP@0.5 (standard split) |
|---|---|---|---|---|
| heldout5 | subsets 2+3 | subset 5 | 0.1598 | 0.3356 |
| heldout2 | subsets 3+5 | subset 2 | 0.1688 | 0.3299 |
| heldout3 | subsets 2+5 | subset 3 | 0.1859 | 0.3955 |
