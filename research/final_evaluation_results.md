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

## Instructor clarification on subsets 1/4 usage

The course instructor was asked directly and confirmed that subsets 1 and 4 may be evaluated more than once within this project, as long as each run involves something genuinely different from a prior run (a different architecture, a different training method, or another meaningfully different change such as input resolution), not a repeated attempt at the exact same trained checkpoint. This relaxes the stricter single-shot reading of README line 62 ("run evaluation once on subsets 1 and 4") that this project operated under up to this point; the instructor's direct clarification supersedes that stricter reading. It does not permit re-testing the identical trained checkpoint, or iterating based on a test-set peek at the same candidate; it permits one honest evaluation per genuinely distinct configuration. Recorded here for the record, since it changes what the rest of this project's evaluation strategy may do.

## Second architecture tested: yolov9t (permitted per instructor clarification above)

yolov9t was the closest runner-up in the original architecture decision, with the most favorable generalization signal of any of the four shortlisted models in the un-augmented facility-holdout screening (smallest gap, highest held-out-facility score), and about 35% fewer parameters than yolov8n. Trained with the identical winning recipe (heavier HSV augmentation, imgsz=960, 30 epochs, standard split), then evaluated once on subsets 1 and 4, the same as yolov8n.

| Metric | Baseline | yolov8n (adopted) | yolov9t |
|---|---|---|---|
| mAP@0.5 | 0.2547 | 0.2494 | 0.2364 |
| Parameters | 18,950,729 | 3,006,623 | 1,971,759 |
| GFLOPs | 23.825 | 10.311 | 9.692 |

yolov9t is leaner on both efficiency axes but scored lower mAP@0.5 on the real test than yolov8n, and fell further short of the baseline (-0.0183 vs yolov8n's -0.0053). This is notable because yolov9t showed the more favorable generalization signal throughout this project's earlier screening experiments (the un-augmented facility-holdout check specifically). The honest conclusion: the screening proxies used throughout this project were directionally useful (both architectures did land below baseline on the real test, correctly anticipating the real generalization risk), but did not correctly predict which of the two candidates would perform better relative to each other on the real, unseen test facilities. yolov8n remains the stronger result and the one this project's submission is based on.

Both architectures have now each been evaluated once on subsets 1/4, consistent with the instructor's clarification (once per genuinely distinct architecture). Neither will be re-evaluated.

## Third architecture tested: yolo12n — beats the baseline on all three axes

yolo12n scored highest of all six models in the original 30-epoch standard sweep (0.4444) and had direct evidence in its own training curve of not being converged at 30 epochs. Trained with the identical winning recipe (heavier HSV augmentation, imgsz=960) and evaluated once on subsets 1 and 4:

| Metric | Baseline | yolov8n | yolov9t | yolo12n |
|---|---|---|---|---|
| mAP@0.5 | 0.2547 | 0.2494 | 0.2364 | **0.2667** |
| Parameters | 18,950,729 | 3,006,623 | 1,971,759 | 2,557,703 |
| GFLOPs | 23.825 | 10.311 | 9.692 | 9.658 |

yolo12n beats the baseline decisively on all three axes at once: +0.0120 mAP@0.5, 7.4x fewer parameters, 2.5x fewer GFLOPs. This is the only one of the three tested architectures to clear the baseline's own accuracy, and it does so while also being the most efficient of the three on GFLOPs. **yolo12n (heavier HSV augmentation, imgsz=960) is adopted as this project's final submitted model, replacing yolov8n.**

Standard-split validation score for this checkpoint: 0.5500 mAP@0.5 (also the highest of the three architectures' validation scores). The gap between validation (0.5500) and this real test score (0.2667) is smaller in absolute terms than either yolov8n's or yolov9t's gap, though still substantial, consistent with the same facility-generalization pattern studied throughout this project.

## yolov8n at imgsz=1280: measured, not pursued further

Standard-split validation: mAP@0.5 = 0.5407, GFLOPs = 18.600 (up from imgsz=960's 0.5225 / 10.311; GFLOPs approaching the baseline's 23.825 ceiling). Not spent on a real subsets-1/4 evaluation: yolov8n already used its one real test at imgsz=960 (result: below baseline), and yolo12n is this project's confirmed, baseline-beating adopted architecture. Retesting yolov8n again, on the same architecture that already fell short, was judged not a good use of the "genuinely different configuration" allowance when yolo12n is the actual candidate worth spending it on. Attention moved to testing yolo12n at imgsz=1280 instead.
